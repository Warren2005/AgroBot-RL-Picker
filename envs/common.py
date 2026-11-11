"""Pieces of the GraspEnv contract shared by every environment (MuJoCo, PyBullet, dummy).

See SPEC.md section 3 (reward) and section 4 (termination).
"""

MAX_ATTEMPTS = 100
R_FIRST_TRY = 1.5
R_LATER_SUCCESS = 1.0
R_FAILURE = -0.1


def grasp_reward(success: bool, attempt: int) -> float:
    """Eq. 11. `attempt` is 1-indexed: the attempt that was just executed."""
    if success:
        return R_FIRST_TRY if attempt == 1 else R_LATER_SUCCESS
    return R_FAILURE


def episode_end(success: bool, attempt: int, max_attempts: int = MAX_ATTEMPTS) -> tuple[bool, bool]:
    """Return (terminated, truncated).

    terminated: the grasp succeeded (a real end of the task).
    truncated: ran out of attempts without success (a time limit, not a task end).
    SAC's bootstrap mask uses `terminated` only (SPEC.md section 4).
    """
    terminated = bool(success)
    truncated = (not success) and attempt >= max_attempts
    return terminated, truncated
