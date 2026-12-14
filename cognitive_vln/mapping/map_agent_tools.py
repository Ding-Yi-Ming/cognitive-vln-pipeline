"""Compatibility action adapter; the original validator stays authoritative."""

def legacy_action_adapter(response,request):
    # Do not normalize/reinterpret an invalid response: manual.py must still
    # route it through its established correction and loop-guard machinery.
    return response
