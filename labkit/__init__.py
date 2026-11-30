"""labkit: bộ công cụ cho Lab Ngày 1 (Track 4), huấn luyện MLP nhận biển báo GTSRB trên CPU.

Dùng trong notebook::

    import labkit as L
    L.set_student("SV0123", "MÃ-PHIÊN")
    data = L.load_data()
    r = L.run(L.CONFIG_A, "A")
    L.viz.report(r)
"""
__version__ = "1.1.0"

from . import viz                                                    # noqa: E402,F401
from .data import CLASS_NAMES, N_CLASSES, Dataset, split_train_val   # noqa: E402,F401
from .features import N_FEATURES, extract_features, show_hog         # noqa: E402,F401
from .model import CHECKPOINT_FORMAT_VERSION, build_net, load_model  # noqa: E402,F401
from .submit import VAL_GATE, make_predictions, save_submission      # noqa: E402,F401
from .train import (CONFIG_A, Run, check_step0, feature_stats, load_data, overfit_one_batch,   # noqa: E402,F401
                    predict, run, set_log, set_student, student_seed)
