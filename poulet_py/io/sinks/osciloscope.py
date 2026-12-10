try:
    from poulet_py.io import BaseEvent, BaseSink, SinkEvent
    from poulet_py.utils.visualizers import Oscilloscope
except Exception as e:
    raise e


class OscSink(BaseSink, Oscilloscope):
    def _open(self) -> None:
        Oscilloscope.open(self)

    def _close(self) -> None:
        Oscilloscope.close(self)

    def _on_event(self, event: BaseEvent) -> None:
        if isinstance(event, SinkEvent):
            self.add_data({event.name: event.payload})
