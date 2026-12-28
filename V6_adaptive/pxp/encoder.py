import numpy as np

SHAPE = (240, 240, 155)


def encode(volume):
    """Run-length encode a 3D label volume into 'value length value length ...'."""
    v = np.asarray(volume).ravel(order="C").astype(np.int64)
    change = np.flatnonzero(v[1:] != v[:-1]) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [v.size])))
    values = v[starts]
    return " ".join(map(str, np.column_stack((values, lengths)).ravel().tolist()))


def decode(text):
    """Inverse of encode(): returns an int8 array of shape (240, 240, 155)."""
    tok = np.array(text.split(), dtype=np.int64)
    return np.repeat(tok[0::2].astype(np.int8), tok[1::2]).reshape(SHAPE)
