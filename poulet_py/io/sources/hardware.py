try:
    from numpy import ndarray, zeros
    from pydantic import Field, PrivateAttr

    from poulet_py import LOGGER, precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType, BaseHardware, BaseStimulator
    from poulet_py.io import BaseSource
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

    def _fire(self) -> bool:
        if isinstance(self.device, BaseStimulator):
            for st in self._stimuli:
                self.device.start_stimulus(st)

                if self.device.acquisition_type == AcquisitionType.FINITE:
                    self.device.start_capture()

                    while self.device.stimulus_running:
                        sample = self.device.read_sample()

                        if sample is None:
                            LOGGER.error(
                                f"{type(self).__name__} error in reading sample, drop sample"
                            )
                            continue

                        self._write_samples(sample)

                    self.device.stop_capture()
        else:
            precise_sleep(self._max_stimulus_duration_ms / 1000.0)

        return True

    def _acquire(self) -> None:
        if self.device.acquisition_type == AcquisitionType.CONTINUOUS:
            samples = self.device.read_many_sample(data=self._temp_buffer)
            self._write_samples(self._temp_buffer[:samples])
