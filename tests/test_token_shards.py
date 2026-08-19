import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tepid_h1.data.token_shards import (
    DeterministicBatchCursor,
    DistributedBatchConfig,
    MemoryMappedTokenCorpus,
    load_token_manifest,
    pack_jsonl_token_corpus,
    write_token_manifest,
    write_token_shard,
)


class TokenShardTests(unittest.TestCase):
    def _build_corpus(self, directory: str) -> Path:
        root = Path(directory)
        first = root / "tokens-00000.bin"
        second = root / "tokens-00001.bin"
        write_token_shard(
            ([1, 2, 3], [4, 5, 6], [7, 8, 9]),
            first,
            vocab_size=256,
            eos_token_id=255,
        )
        write_token_shard(
            ([10, 11, 12], [13, 14, 15], [16, 17, 18]),
            second,
            vocab_size=256,
            eos_token_id=255,
        )
        manifest = root / "manifest.json"
        write_token_manifest(
            manifest,
            corpus_id="test-corpus-v1",
            vocab_size=256,
            eos_token_id=255,
            shard_paths=(first, second),
        )
        return manifest

    def test_atomic_shards_and_manifest_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            manifest = load_token_manifest(manifest_path)

            self.assertEqual(manifest.corpus_id, "test-corpus-v1")
            self.assertEqual(manifest.schema_version, 2)
            self.assertEqual(manifest.tokenizer_vocab_size, 256)
            self.assertEqual(manifest.total_tokens, 24)
            self.assertEqual(len(manifest.shards), 2)
            self.assertTrue(all(shard.byte_count == 48 for shard in manifest.shards))
            self.assertEqual([shard.max_token_id for shard in manifest.shards], [255, 255])
            self.assertFalse(list(Path(directory).glob("*.partial")))

    def test_memory_mapped_sequences_pack_with_eos_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            with MemoryMappedTokenCorpus(manifest_path, sequence_length=3) as corpus:
                self.assertEqual(corpus.sample_count, 6)
                np.testing.assert_array_equal(corpus.read_sequence(0), [1, 2, 3, 255])
                np.testing.assert_array_equal(corpus.read_sequence(5), [16, 17, 18, 255])

    def test_distributed_ranks_receive_disjoint_deterministic_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            with MemoryMappedTokenCorpus(manifest_path, sequence_length=3) as corpus:
                rank_zero = DeterministicBatchCursor(
                    corpus,
                    DistributedBatchConfig(
                        sequence_length=3,
                        micro_batch_size=1,
                        gradient_accumulation_steps=2,
                        world_size=2,
                        rank=0,
                        seed=17,
                    ),
                )
                rank_one = DeterministicBatchCursor(
                    corpus,
                    DistributedBatchConfig(
                        sequence_length=3,
                        micro_batch_size=1,
                        gradient_accumulation_steps=2,
                        world_size=2,
                        rank=1,
                        seed=17,
                    ),
                )

                zero_indices = rank_zero.sample_indices_for_step()
                one_indices = rank_one.sample_indices_for_step()
                flat_zero = {index for batch in zero_indices for index in batch}
                flat_one = {index for batch in one_indices for index in batch}
                self.assertFalse(flat_zero & flat_one)
                self.assertEqual(len(flat_zero | flat_one), 4)
                self.assertEqual(rank_zero.sample_indices_for_step(), zero_indices)

    def test_cursor_state_reproduces_exact_next_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            with MemoryMappedTokenCorpus(manifest_path, sequence_length=3) as corpus:
                config = DistributedBatchConfig(
                    sequence_length=3,
                    micro_batch_size=2,
                    gradient_accumulation_steps=1,
                    world_size=1,
                    rank=0,
                    seed=23,
                )
                original = DeterministicBatchCursor(corpus, config)
                original.advance()
                state = original.state_dict()
                expected_indices = original.sample_indices_for_step()
                expected_batches = original.batches_for_step()

                restored = DeterministicBatchCursor(corpus, config)
                restored.load_state_dict(state)

                self.assertEqual(restored.sample_indices_for_step(), expected_indices)
                for actual, expected in zip(
                    restored.batches_for_step(),
                    expected_batches,
                    strict=True,
                ):
                    np.testing.assert_array_equal(actual, expected)

    def test_checksum_tampering_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            shard_path = manifest_path.parent / payload["shards"][0]["path"]
            with shard_path.open("r+b") as handle:
                handle.seek(0)
                handle.write((99).to_bytes(4, "little"))

            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_token_manifest(manifest_path)

    def test_jsonl_pack_streams_one_shard_per_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.jsonl"
            second = root / "second.jsonl"
            first.write_text(
                '{"id":"a","token_ids":[1,2,3]}\n'
                '{"id":"b","token_ids":[4,5,6]}\n',
                encoding="utf-8",
            )
            second.write_text(
                '{"id":"c","token_ids":[7,8,9]}\n',
                encoding="utf-8",
            )

            manifest = pack_jsonl_token_corpus(
                (first, second),
                root / "packed",
                corpus_id="packed-v1",
                vocab_size=32,
                eos_token_id=31,
            )

            self.assertEqual(len(manifest.shards), 2)
            self.assertEqual(manifest.total_tokens, 12)
            loaded = load_token_manifest(root / "packed" / "manifest.json")
            self.assertEqual(loaded.content_sha256, manifest.content_sha256)

    def test_legacy_v1_manifest_remains_readable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = self._build_corpus(directory)
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            content = {
                "schema_version": 1,
                "corpus_id": payload["corpus_id"],
                "vocab_size": payload["vocab_size"],
                "eos_token_id": payload["eos_token_id"],
                "shards": [
                    {key: value for key, value in shard.items() if key != "max_token_id"}
                    for shard in payload["shards"]
                ],
                "total_tokens": payload["total_tokens"],
            }
            encoded = json.dumps(
                content,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            content["content_sha256"] = hashlib.sha256(encoded).hexdigest()
            manifest_path.write_text(json.dumps(content), encoding="utf-8")

            manifest = load_token_manifest(manifest_path)

            self.assertEqual(manifest.schema_version, 1)
            self.assertIsNone(manifest.tokenizer_vocab_size)
            self.assertTrue(all(shard.max_token_id is None for shard in manifest.shards))

    def test_jsonl_pack_refuses_non_empty_destination(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text('{"token_ids":[1]}\n', encoding="utf-8")
            output = root / "packed"
            output.mkdir()
            (output / "owned.txt").write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "empty"):
                pack_jsonl_token_corpus(
                    (source,),
                    output,
                    corpus_id="packed-v1",
                    vocab_size=8,
                    eos_token_id=7,
                )
            self.assertEqual((output / "owned.txt").read_text(encoding="utf-8"), "keep")

    def test_manifest_rejects_shards_outside_its_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            shard = Path(outside) / "outside.bin"
            write_token_shard(([1, 2, 3],), shard, vocab_size=8, eos_token_id=7)

            with self.assertRaisesRegex(ValueError, "below the manifest directory"):
                write_token_manifest(
                    Path(directory) / "manifest.json",
                    corpus_id="test",
                    vocab_size=8,
                    eos_token_id=7,
                    shard_paths=(shard,),
                )

    def test_manifest_rejects_model_reserved_token_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "tokens.bin"
            write_token_shard(([1, 80_000],), shard, vocab_size=81_920, eos_token_id=2)

            with self.assertRaisesRegex(ValueError, "outside tokenizer vocabulary"):
                write_token_manifest(
                    root / "manifest.json",
                    corpus_id="m1-invalid-reserved-id",
                    vocab_size=81_920,
                    tokenizer_vocab_size=80_000,
                    eos_token_id=2,
                    shard_paths=(shard,),
                )

    def test_invalid_tokens_and_cursor_recipe_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "outside"):
                write_token_shard(
                    ([1, 9],),
                    Path(directory) / "bad.bin",
                    vocab_size=8,
                    eos_token_id=7,
                )
            with self.assertRaisesRegex(ValueError, "rank"):
                DistributedBatchConfig(
                    sequence_length=3,
                    micro_batch_size=1,
                    gradient_accumulation_steps=1,
                    world_size=2,
                    rank=2,
                    seed=1,
                )


if __name__ == "__main__":
    unittest.main()
