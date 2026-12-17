try:
    from collections.abc import Sequence

    from numpy import ndarray, zeros
    from pydantic import Field, PrivateAttr

    from poulet_py import LOGGER
    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType, BaseHardware, BaseStimulator
    from poulet_py.io import BaseSource
    from poulet_py.stimulus import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'sources' module. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class HardwareSource(BaseSource):
    device: BaseHardware = Field(...)

    _temp_buffer: ndarray = PrivateAttr()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return self.device._get_sample_spec()

    def _open(self) -> None:
        self.device.open()
        spec = self._get_sample_spec()
        self._temp_buffer = zeros(self.buffer_size, dtype=[("timestamp", "uint64"), *spec])

    def _close(self) -> None:
        self.device.close()

    def _on_stimuli(self, stimuli: Sequence[BaseStimulus]) -> None:
        if isinstance(self.device, BaseStimulator):
            self.device.start_stimuli(stimuli)
        # TODO move this to another function?
        if self.device.acquisition_type == AcquisitionType.FINITE:
            self.device.start_capture()

            for st in stimuli:
                while st.running:
                    sample = self.device.read_sample()

                    if sample is None:
                        LOGGER.error(f"{type(self).__name__} error in reading sample, drop sample")
                        continue

                    self._write_samples(sample)

            self.device.stop_capture()

    def _continuous_acquisition(self) -> None:
        if self.device.acquisition_type == AcquisitionType.CONTINUOUS:
            samples = self.device.read_many_sample(data=self._temp_buffer)
            self._write_samples(self._temp_buffer[:samples])
