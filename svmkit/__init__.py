"""svmkit: support vector machines from first principles in NumPy."""
from .kernels import Kernel, QMatrix
from .models import SVC, SVR, OneClassSVM
from .probability import pairwise_coupling, platt_fit, platt_predict
from .smo import SMOResult, solve

__all__ = ["Kernel", "QMatrix", "SVC", "SVR", "OneClassSVM", "solve", "SMOResult",
           "platt_fit", "platt_predict", "pairwise_coupling"]
__version__ = "1.0.0"
