"""
Auto-rotating 3D brain built with pure CSS 3D (no JavaScript, no iframe).
It starts by itself, so nobody has to press Play. Used on the login page and Home.
"""
import numpy as np
import streamlit as st

_TEMPLATE = """
.nv-stage{position:relative;width:100%;height:__H__px;overflow:hidden;border-radius:18px;border:1px solid rgba(95,177,255,.18);
background:radial-gradient(circle at __BX__% 48%,rgba(47,125,246,.28),transparent 55%),radial-gradient(circle at 10% 88%,rgba(130,70,255,.16),transparent 42%),linear-gradient(135deg,#050b14,#091827 55%,#07111f);
perspective:1200px;perspective-origin:__BX__% 50%}
.nv-tilt{position:absolute;left:__BX__%;top:50%;width:0;height:0;transform-style:preserve-3d;transform:rotateX(-14deg) rotateZ(4deg)}
.nv-spin{position:absolute;left:0;top:0;width:0;height:0;transform-style:preserve-3d;will-change:transform;animation:nvspin __DUR__s linear infinite}
.nv-spin i{position:absolute;left:0;top:0;display:block;border-radius:50%;transform-style:preserve-3d}
.nv-spin i.s0{width:3px;height:3px}.nv-spin i.s1{width:4.2px;height:4.2px}.nv-spin i.s2{width:5.4px;height:5.4px}
__COLORS__
.nv-spin i::after{content:"";position:absolute;left:0;top:0;width:100%;height:100%;border-radius:50%;background:inherit;transform:rotateY(90deg)}
.nv-spin i.hp{width:5px;height:5px;background:#fb923c;box-shadow:0 0 9px 3px rgba(251,146,60,.6)}
.nv-ring{position:absolute;border-radius:50%;border:1px solid rgba(95,177,255,.30)}
.nv-ring::after{content:"";position:absolute;left:50%;top:-4px;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:#7dd3fc;box-shadow:0 0 12px 3px rgba(125,211,252,.9)}
.nv-ring.a{left:-__RA__px;top:-__RA__px;width:__DA__px;height:__DA__px;animation:nvring 22s linear infinite}
.nv-ring.b{left:-__RB__px;top:-__RB__px;width:__DB__px;height:__DB__px;animation:nvring2 30s linear infinite reverse}
.nv-scan{position:absolute;left:-__RS__px;top:-__RS__px;width:__DS__px;height:__DS__px;border-radius:50%;
border:1px solid rgba(125,211,252,.7);background:radial-gradient(circle,rgba(95,177,255,.30),rgba(95,177,255,.06) 62%,transparent 70%);
transform:rotateX(90deg) translateZ(-__TR__px);animation:nvscan 5.5s ease-in-out infinite alternate}
@keyframes nvspin{from{transform:rotateY(0deg)}to{transform:rotateY(360deg)}}
@keyframes nvring{from{transform:rotateX(72deg) rotateZ(0deg)}to{transform:rotateX(72deg) rotateZ(360deg)}}
@keyframes nvring2{from{transform:rotateY(74deg) rotateZ(0deg)}to{transform:rotateY(74deg) rotateZ(360deg)}}
@keyframes nvscan{from{transform:rotateX(90deg) translateZ(-__TR__px)}to{transform:rotateX(90deg) translateZ(__TR__px)}}
.nv-copy{position:absolute;left:5%;top:50%;transform:translateY(-50%);width:46%;z-index:5}
.nv-tag{display:inline-block;padding:8px 16px;border:1px solid rgba(105,184,255,.35);border-radius:30px;color:#8fc7ff;font-size:13px;background:rgba(255,255,255,.05);margin-bottom:22px}
.nv-title{font-size:68px;font-weight:800;line-height:1.04;letter-spacing:-2px;
background:linear-gradient(90deg,#ffffff,#7dd3fc,#ffffff);background-size:600px 100%;-webkit-background-clip:text;background-clip:text;color:transparent;-webkit-text-fill-color:transparent}
.nv-sub{font-size:26px;color:#c6d8ec;margin-top:20px;line-height:1.35}
.nv-desc{color:#8397ad;font-size:16px;line-height:1.7;margin-top:16px;max-width:520px}
.nv-chips{display:flex;gap:12px;flex-wrap:wrap;margin-top:28px}
.nv-chips span{padding:11px 16px;border-radius:12px;background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.1);color:#b8c9da;transition:transform .3s,border-color .3s,background .3s}
.nv-chips span:hover{transform:translateY(-6px) scale(1.04);border-color:rgba(95,177,255,.7);background:rgba(42,124,220,.2)}
@media(max-width:900px){.nv-copy{width:90%}.nv-title{font-size:44px}.nv-tilt{left:50%;top:80%;opacity:.5}.nv-stage{perspective-origin:50% 80%}}
"""


QUALITY = {
    # dots per hemisphere, hippocampus dots per side
    "Light": (110, 14),
    "Normal": (200, 22),
    "High": (320, 40),
}


@st.cache_data
def _points(n_per_side, n_hippo, seed=7):
    """Two brain hemispheres plus a hippocampus cluster, in normalised coordinates."""
    rng = np.random.default_rng(seed)
    bx, by, bz = [], [], []
    for side in (-1, 1):
        u = rng.normal(size=(n_per_side, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        fold = 1 + 0.07 * np.sin(9 * u[:, 1] + 4 * u[:, 2]) * np.cos(7 * u[:, 0])
        r = (0.88 + 0.12 * rng.random(n_per_side)) * fold
        bx.append(side * (0.06 + np.abs(u[:, 0]) * 0.62 * r))
        by.append(u[:, 1] * 0.95 * r)
        bz.append(u[:, 2] * 0.72 * r + 0.05)

    hx, hy, hz = [], [], []
    for side in (-1, 1):
        hx.append(side * 0.36 + rng.normal(0, 0.04, n_hippo))
        hy.append(-0.12 + rng.normal(0, 0.16, n_hippo))
        hz.append(-0.28 + rng.normal(0, 0.04, n_hippo))

    size_bucket = rng.integers(0, 3, 2 * n_per_side)
    return (
        np.concatenate(bx), np.concatenate(by), np.concatenate(bz),
        np.concatenate(hx), np.concatenate(hy), np.concatenate(hz),
        size_bucket,
    )


def _color_classes():
    """8 colour classes from deep blue (back of the brain) to light blue (front)."""
    a, b = (30, 58, 138), (125, 211, 252)
    css = []
    for k in range(8):
        t = k / 7
        r, g, bl = [int(a[i] + (b[i] - a[i]) * t) for i in range(3)]
        css.append(f".nv-spin i.c{k}{{background:rgba({r},{g},{bl},.88)}}")
    return "".join(css)


def build_scene(height=560, duration=32, scan=False, hippo=True, copy_html="", bx=50, quality="Light", rings=False):
    """
    Returns ONE line of HTML (CSS + scene). Pass it to st.markdown(..., unsafe_allow_html=True).
    quality: "Light" (smoothest), "Normal" or "High".  Fewer dots = less lag.
    scan / rings: nice to look at but heavy on weak GPUs, so they are OFF by default.
    """
    n_per_side, n_hippo = QUALITY.get(quality, QUALITY["Light"])
    x, y, z, hx, hy, hz, size_bucket = _points(n_per_side, n_hippo)
    s = 0.44 * height

    dots = []
    for i in range(len(x)):
        colour = min(7, max(0, int((y[i] + 0.95) / 1.9 * 8)))
        dots.append(
            f'<i class="c{colour} s{size_bucket[i]}" '
            f'style="transform:translate3d({x[i]*s:.0f}px,{-z[i]*s:.0f}px,{y[i]*s:.0f}px)"></i>'
        )
    if hippo:
        for i in range(len(hx)):
            dots.append(
                f'<i class="hp" style="transform:translate3d({hx[i]*s:.0f}px,{-hz[i]*s:.0f}px,{hy[i]*s:.0f}px)"></i>'
            )

    da, db, ds = height * 0.95, height * 0.80, height * 0.78
    css = _TEMPLATE.replace("__COLORS__", _color_classes())
    for key, value in {
        "__H__": height, "__BX__": bx, "__DUR__": duration,
        "__RA__": da / 2, "__DA__": da, "__RB__": db / 2, "__DB__": db,
        "__RS__": ds / 2, "__DS__": ds, "__TR__": height * 0.34,
    }.items():
        css = css.replace(key, f"{value:g}")
    css = " ".join(line.strip() for line in css.splitlines())

    scan_html = '<div class="nv-scan"></div>' if scan else ""
    ring_html = '<div class="nv-ring a"></div><div class="nv-ring b"></div>' if rings else ""
    scene = (
        '<div class="nv-stage">'
        f"{copy_html}"
        '<div class="nv-tilt" aria-hidden="true">'
        f"{ring_html}"
        f'<div class="nv-spin">{"".join(dots)}</div>'
        f"{scan_html}"
        "</div></div>"
    )
    return f"<style>{css}</style>{scene}"
