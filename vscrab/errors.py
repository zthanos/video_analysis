class AnalysisError(Exception):
    """An analysis that did not finish. code is one of no_person,
    unreadable_video, analysis_failed, internal (see CONTRACT.md)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
