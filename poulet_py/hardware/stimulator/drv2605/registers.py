"""DRV2605L register map and the saved ERM calibration block.

The rated-voltage constants are provisional until the actuator rating is
fixed. A calibration run prints a replacement for this block. Closed-loop
playback then loads those values and does not calibrate on every open.
"""

from typing import Final

DRV2605_ADDR: Final = 0x5A

REG_STATUS: Final = 0x00
REG_MODE: Final = 0x01
REG_RTP_INPUT: Final = 0x02
REG_LIBRARY: Final = 0x03
REG_WAVESEQ1: Final = 0x04
REG_GO: Final = 0x0C
REG_RATED_VOLTAGE: Final = 0x16
REG_OD_CLAMP: Final = 0x17
REG_AUTO_CAL_COMP: Final = 0x18
REG_AUTO_CAL_BEMF: Final = 0x19
REG_FEEDBACK_CONTROL: Final = 0x1A
REG_CONTROL1: Final = 0x1B
REG_CONTROL2: Final = 0x1C
REG_CONTROL3: Final = 0x1D
REG_OL_LRA_PERIOD: Final = 0x20
REG_LRA_PERIOD: Final = 0x22

MODE_INTERNAL_TRIGGER: Final = 0x00
MODE_RTP: Final = 0x05
MODE_AUTO_CALIBRATION: Final = 0x07
MODE_STANDBY: Final = 0x40

LIBRARY_ERM_A: Final = 0x01
LIBRARY_LRA: Final = 0x06

DIAG_RESULT: Final = 0x08
N_ERM_LRA: Final = 0x80
BEMF_GAIN: Final = 0x03
DRIVE_TIME: Final = 0x1F
BIDIR_INPUT: Final = 0x80
SAMPLE_TIME: Final = 0x30
ERM_OPEN_LOOP: Final = 0x20
RTP_UNSIGNED: Final = 0x08
LRA_OPEN_LOOP: Final = 0x01

MODE_CODE_RTP: Final = 0
MODE_CODE_WAVEFORM: Final = 1
LRA_PERIOD_LSB_US: Final = 98.46
REGISTER_FULL_SCALE_V: Final = 5.6
REGISTER_CODE_MAX: Final = 255
RTP_FULL_SCALE: Final = 255
RTP_MIDPOINT: Final = 0x7F
RTP_OPEN_LOOP_SPAN: Final = 128
ERM_RATED_VOLTAGE_LSB_V: Final = 0.02118
LRA_RATED_VOLTAGE_LSB_V: Final = 0.02058
LRA_OD_CLAMP_OPEN_LSB_V: Final = 0.02132
LRA_OD_CLAMP_CLOSED_LSB_V: Final = 0.02122
ERM_DRIVE_TIME: Final = 0x13
LRA_DRIVE_TIME_NUMERATOR: Final = 500.0
LRA_DRIVE_TIME_OFFSET: Final = 0.5
LRA_DRIVE_TIME_STEP: Final = 0.1
DRIVE_TIME_MAX: Final = 31
OL_PERIOD_MIN: Final = 1
OL_PERIOD_MAX: Final = 127
VOLTAGE_MATCH_ABS_TOL_V: Final = 1e-6
LRA_BLANKING_S: Final = 300e-6
LRA_OD_TIME_S: Final = 800e-6
LRA_SAMPLE_COUNT: Final = 4.0
SETUP_BLOCK_LEN: Final = 8
SETUP_COMP: Final = 2
SETUP_BEMF: Final = 3
SETUP_FEEDBACK: Final = 4
SETUP_CONTROL1: Final = 5
SETUP_CONTROL2: Final = 6
SETUP_CONTROL3: Final = 7
CAL_RESULT_LEN: Final = 3
WAVEFORM_SLOTS: Final = 8

LRA_SAMPLE_TIME_US: Final = (150, 200, 250, 300)

CURRENT_ERM_RATED_VOLTAGE: Final = 3.0
CURRENT_ERM_MAXIMUM_VOLTAGE: Final = 5.0
CURRENT_ERM_CALIBRATED_RATED_VOLTAGE: Final = 3.0
CURRENT_ERM_CALIBRATED_MAXIMUM_VOLTAGE: Final = 5.0
CURRENT_ERM_AUTO_CAL_COMP: Final = 0x05
CURRENT_ERM_AUTO_CAL_BEMF: Final = 0xA5
CURRENT_ERM_BEMF_GAIN: Final = 0x01

EDGE_FIELDS: Final = (
    ("time_roundtrip", "uint64"),
    ("mode", "uint8"),
    ("waveform", "uint8"),
    ("repeat_count", "uint8"),
    ("drive_voltage", "float32"),
    ("drive_value", "uint8"),
    ("maximum_voltage", "float32"),
    ("od_clamp", "uint8"),
    ("motor_type", "uint8"),
    ("loop_mode", "uint8"),
    ("resonance_frequency_hz", "float32"),
)
