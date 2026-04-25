from pathlib import Path


def load_env():
    try:
        from dotenv import load_dotenv
    except Exception:
        return
    env_path = Path(".env")
    load_dotenv(dotenv_path=env_path if env_path.exists() else None)
