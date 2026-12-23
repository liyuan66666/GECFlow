from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from .formal_proposers import StrictSourceProposer


class CustomNativeWorker(Worker):
    def init_device(self):
        super().init_device()
        self.model_runner.drafter = NgramProposer(self.vllm_config)


class StrictSourceWorker(Worker):
    def init_device(self):
        super().init_device()
        self.model_runner.drafter = StrictSourceProposer(self.vllm_config)
