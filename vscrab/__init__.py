"""video_scrabber: local sports pose analysis (tennis, running).

    from vscrab import analyze_video
    analyze_video("match.mp4", "analysis/", sport="tennis", hand="right")
"""
__version__ = "0.4.0"  # the only place it is written; also the module_version and the git tag

from .api import AnalysisError, analyze_video  # noqa: E402
from .result import SCHEMA_VERSION  # noqa: E402

__all__ = ["AnalysisError", "SCHEMA_VERSION", "__version__", "analyze_video"]
