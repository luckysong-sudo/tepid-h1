"""Tests for example scripts."""
import unittest
from unittest.mock import MagicMock, patch


class TrainExampleTests(unittest.TestCase):
    def test_import_examples(self):
        from examples import train_example
        self.assertTrue(hasattr(train_example, 'main'))


class AgentExampleTests(unittest.TestCase):
    def test_import_examples(self):
        from examples import agent_example
        self.assertTrue(hasattr(agent_example, 'main'))

    @patch('examples.agent_example.AgentRuntime')
    def test_agent_example_runs(self, mock_runtime):
        from examples.agent_example import main
        mock_instance = MagicMock()
        mock_instance.run.return_value = MagicMock(content="test", evidence_call_ids=("1",))
        mock_runtime.return_value = mock_instance
        with patch('sys.argv', ['agent_example.py', 'test task']):
            result = main()
            self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main()