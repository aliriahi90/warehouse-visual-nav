"""Fast shutdown only for dedicated headless CLIs with committed output files."""
import os
import sys

def close_app(app, headless, success):
    if headless:
        sys.stdout.flush()
        sys.stderr.flush()
        # Isaac Sim 5.1 fast close does not expose an exit-code argument.
        # Preserve unsuccessful status (otherwise fast close can return zero).
        if not success:
            os._exit(1)
        app.close(wait_for_replicator=False, skip_cleanup=True)
    else:
        app.close()
