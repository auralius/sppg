import io, sys, struct, zlib, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import receive_screenshot as r
p = struct.pack('>5H', 0xf800,0x07e0,0x001f,0xffff,0) + b'\x00\x00'*(r.WIDTH*r.HEIGHT-5)
h = b'SPPG_SCREEN_V1 320 170 108800\n'
t = b'\nSPPG_SCREEN_END %08X\n' % zlib.crc32(p)
assert r.read_frame(io.BytesIO(p+t),h)==p
im = r.rgb565_image(p)
assert [im.getpixel((i,0)) for i in range(5)] == [(255,0,0),(0,255,0),(0,0,255),(255,255,255),(0,0,0)]
try:
    r.read_frame(io.BytesIO(bytes([p[0]^1])+p[1:]+t),h)
    raise AssertionError('CRC error was not rejected')
except ValueError as e:
    assert 'CRC mismatch' in str(e)
try:
    r.read_frame(io.BytesIO(p[:100]),h,timeout=.01)
    raise AssertionError('truncated frame accepted')
except TimeoutError: pass
with tempfile.TemporaryDirectory() as td:
    path=r.save_frame(p,Path(td),3)
    assert r.Image.open(path).size==(320,170)
    assert r.Image.open(next(Path(td).glob('*_3x.png'))).size==(960,510)
print('PASS: frame protocol, CRC rejection, truncation, RGB565 colors/order, native and 3x PNG.')
