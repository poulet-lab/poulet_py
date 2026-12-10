try:
    from time import monotonic_ns

    from pydantic import Field

    from poulet_py import LOGGER, dumps
    from poulet_py.hardware import SAMPLE_SPEC
    from poulet_py.io import BaseSource
except ImportError as e:
    raise ImportError("""
Missing 'sources' module. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class StimuliMetadataSource(BaseSource):
    max_string_length: int = Field(
        default=512,
        description="Maximum length of the JSON string for metadata. "
        "Longer strings will be truncated.",
    )

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return [("metadata", f"S{self.max_string_length}")]

    def _open(self) -> None:
        pass

    def _close(self) -> None:
        pass

    def _fire(self) -> bool:
        timestamp = monotonic_ns()
        meta = [
            {type(st).__name__: st.model_dump(exclude_unset=True, exclude_none=True)}
            for st in self._stimuli
        ]

        json_data = dumps(meta)

        if len(json_data) >= self.max_string_length:
            LOGGER.warning(
                f"Metadata JSON truncated from {len(json_data)} to {self.max_string_length} bytes"
            )
            json_data = json_data[: self.max_string_length]

        self._write_sample((timestamp, json_data))

        return True
