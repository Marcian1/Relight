import os

# The app never goes online by itself. Without these, the AI libraries fetch optional code from the internet.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
