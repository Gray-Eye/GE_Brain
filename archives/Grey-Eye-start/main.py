import os, sys
from dotenv import load_dotenv

load_dotenv()

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from ge_core.config import GEConfig
from ge_core.session_manager import SessionManager
from tools.backup_brain import ge_memory_backup


_MODEL_PATHS = {
    "phi3": os.path.join(_HERE, "models", "phi3", "Modelfile"),
    "gemma-4-e2b-it": os.path.join(_HERE, "models", "gemma-4-E2B-it", "Modelfile"),
}


def main():
    ge_memory_backup()
    config = GEConfig.from_env()

    if config.auth_pin:
        import getpass
        for _ in range(3):
            if getpass.getpass("PIN: ") == config.auth_pin:
                break
            print("Access denied")
        else:
            print("Too many attempts.")
            sys.exit(1)

    model = os.getenv("GE_MODEL", "")
    if "--interactive" in sys.argv or not model:
        print("Models: 1) phi3  2) gemma-4-e2b-it")
        model = {"1": "phi3", "2": "gemma-4-e2b-it"}.get(
            input("Select [2]: ").strip() or "2", "gemma-4-e2b-it"
        )

    config.model_name = model
    SessionManager(config, _MODEL_PATHS.get(model, "")).run()


if __name__ == "__main__":
    main()
