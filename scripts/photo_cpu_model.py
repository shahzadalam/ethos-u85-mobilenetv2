"""Prepare the numerically validated CPU model for the photo runner."""
import hashlib
import struct

ORIGINAL = "8d2e2b951dfaed2c948255ff3ce262b29950efc86a19e35f158674bd7d39bdae"
CORRECTED = "e5c45cc1ca22dba6b9499c31386a69d6e57080efc8214e4f5336a3b711c61ca2"

# Each tuple points to a bias dequantization instruction's zero-point argument
# and an existing Int64 zero vector with the exact same shape and values.
# These locations and tensor IDs apply exclusively to the hash-checked file.
BIAS_ARGUMENTS = [
    (29896, 103), (29408, 103), (28920, 13), (28596, 229), (28108, 229),
    (27620, 49), (27236, 61), (26748, 61), (26260, 49), (25772, 61),
    (25284, 61), (24796, 103), (24412, 115), (23924, 115), (23436, 103),
    (22888, 115), (22400, 115), (21912, 103), (21424, 115), (20936, 115),
    (20448, 175), (20064, 187), (19576, 187), (19088, 175), (18540, 187),
    (18052, 187), (17564, 175), (17016, 187), (16528, 187), (16040, 175),
    (15552, 187), (15064, 187), (14576, 229), (14192, 241), (13704, 241),
    (13216, 229), (12668, 241), (12180, 241), (11692, 229), (11204, 241),
    (10716, 241), (10228, 283), (9844, 295), (9356, 295), (8868, 283),
    (8320, 295), (7832, 295), (7344, 283), (6856, 295), (6368, 295),
    (5880, 301), (5556, 307), (4620, 313),
]


def prepare_cpu_model(source, destination):
    data = bytearray(source.read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    if digest == CORRECTED:
        destination.write_bytes(data)
        return
    if digest != ORIGINAL:
        raise ValueError("Unexpected CPU PTE. Verify assets/models/SHA256SUMS.")
    for location, tensor_index in BIAS_ARGUMENTS:
        struct.pack_into("<I", data, location, tensor_index)
    if hashlib.sha256(data).hexdigest() != CORRECTED:
        raise ValueError("Corrected photo model failed its checksum.")
    destination.write_bytes(data)
