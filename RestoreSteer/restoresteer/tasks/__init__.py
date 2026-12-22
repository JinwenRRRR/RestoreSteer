from . import blur, colorization, haze, low_light, noise, super_resolution

BUILDERS = {
    "BLUR": blur.build,
    "COLORIZATION": colorization.build,
    "HAZE": haze.build,
    "LOW_LIGHT": low_light.build,
    "NOISE": noise.build,
    "SUPER_RESOLUTION": super_resolution.build,
}
