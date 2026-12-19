"""Convenience entry: online PPO, feature reuse and model-specific compute."""
import sys
from thesisgnn.cli.adaptive import main


if __name__ == '__main__':
    defaults = ['--joint-chapters', '--execution-space', 'shared',
                '--controllers', 'ppo-resource', '--lookahead', '16',
                '--score-discard', '16', '--training-gaps']
    sys.argv = [sys.argv[0], *defaults, *sys.argv[1:]]
    main()
