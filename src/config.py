from pathlib import Path


class Config:

    # =====================================
    # PROJECT INFORMATION
    # =====================================

    PROJECT_NAME = "Soronexa"

    MODEL_NAME = "Soronexa STT"

    MODEL_VERSION = "V3"

    SEED = 42

    # =====================================
    # DIRECTORIES
    # =====================================

    ROOT_DIR = Path(__file__).resolve().parent.parent

    DATA_DIR = ROOT_DIR / "data" / "raw" / "LibriSpeech"

    CHECKPOINT_DIR = ROOT_DIR / "checkpoints" / "v3"

    MODEL_DIR = ROOT_DIR / "models"

    LOG_DIR = ROOT_DIR / "logs" / "v3"

    # =====================================
    # DATASETS
    # =====================================

    TRAIN_SUBSETS = (
        "train-clean-100",
        "train-clean-360"
    )

    VALIDATION_SUBSETS = (
        "dev-clean",
    )

    TEST_SUBSETS = (
        "test-clean",
    )

    # =====================================
    # AUDIO PROCESSING
    # =====================================

    SAMPLE_RATE = 16000

    N_FFT = 512

    WINDOW_LENGTH = 400

    HOP_LENGTH = 160

    INPUT_FEATURES = 257

    # =====================================
    # MODEL ARCHITECTURE
    # =====================================

    HIDDEN_SIZE = 512

    NUM_LAYERS = 5

    VOCAB_SIZE = 29

    DROPOUT = 0.15

    # =====================================
    # TRAINING
    # =====================================

    DEVICE = "cuda"

    BATCH_SIZE = 32

    VALIDATION_BATCH_SIZE = 16

    NUM_WORKERS = 0

    PIN_MEMORY = True

    MAX_EPOCHS = 30

    LEARNING_RATE = 0.0003

    WEIGHT_DECAY = 0.01

    GRADIENT_CLIP = 5.0

    MIXED_PRECISION = False

    GRADIENT_ACCUMULATION = 1

    # =====================================
    # LEARNING RATE SCHEDULER
    # =====================================

    LR_FACTOR = 0.5

    LR_PATIENCE = 2

    MIN_LEARNING_RATE = 0.000001

    # =====================================
    # CHECKPOINT SETTINGS
    # =====================================

    AUTO_RESUME = True

    CHECKPOINT_INTERVAL = 500

    KEEP_LAST_EPOCHS = 3

    SAVE_BEST_MODEL = True

    # =====================================
    # MONITORING
    # =====================================

    LOG_INTERVAL = 25

    VALIDATE_EVERY = 1

    EARLY_STOPPING_PATIENCE = 7

    # =====================================
    # MODEL CONFIGURATION
    # =====================================

    @classmethod
    def model_config(cls):

        return {
            "input_features": cls.INPUT_FEATURES,
            "hidden_size": cls.HIDDEN_SIZE,
            "num_layers": cls.NUM_LAYERS,
            "vocab_size": cls.VOCAB_SIZE,
            "dropout": cls.DROPOUT
        }

    @classmethod
    def checkpoint_config(cls):

        return {
            "model": cls.model_config(),
            "batch_size": cls.BATCH_SIZE,
            "seed": cls.SEED,
            "train_subsets": cls.TRAIN_SUBSETS,
            "sample_rate": cls.SAMPLE_RATE,
            "n_fft": cls.N_FFT,
            "window_length": cls.WINDOW_LENGTH,
            "hop_length": cls.HOP_LENGTH,
            "mixed_precision": cls.MIXED_PRECISION,
            "gradient_accumulation": cls.GRADIENT_ACCUMULATION
        }

    @classmethod
    def create_directories(cls):

        directories = [
            cls.CHECKPOINT_DIR,
            cls.MODEL_DIR,
            cls.LOG_DIR
        ]

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True
            )