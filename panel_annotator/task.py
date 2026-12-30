import traceback

from PySide6.QtCore import QThread, Signal

from . import inference


class Task(QThread):
    report = Signal(str)
    plan = Signal(object)
    tile = Signal(int, bool)

    def __init__(self, fn, interruptible=False):
        super().__init__()
        self.fn = fn
        self.control = (
            inference.JobControl(self.report.emit, self.plan.emit, self.tile.emit)
            if interruptible
            else None
        )
        self.error = None
        self.result = None

    def take_result(self):
        # Qt may retain the thread wrapper after completion. Release closures
        # and model references immediately, even on failure or cancellation.
        result = self.result
        self.fn = self.result = None
        return result

    def run(self):
        try:
            self.result = self.fn(self.control or self.report.emit)
        except inference.InferenceStopped:
            self.result = "Stopped. Completed automatic images were saved. Any unfinished replacement batch was discarded."
        except Exception as ex:
            traceback.print_exc()
            self.error = str(ex) or type(ex).__name__
