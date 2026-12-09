"""robot.segment() in the Sim2Sim episodes: evo.segmentation, with the calls counted."""

from __future__ import annotations

from evo import segmentation, services


class Segmenter:
    def __init__(self):
        self.url, self.calls = services.url("sam3_text"), 0

    def alive(self):
        return services.alive("sam3_text")

    def require(self):
        """Raises if the service does not answer: an episode without it would fail for a reason
        that is the harness's, not the program's."""
        if not self.alive():
            raise RuntimeError(f"the SAM3 text service does not answer at {self.url}")

    def segment(self, img, phrase):
        self.calls += 1
        return segmentation.segment(img, phrase)
