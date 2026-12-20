import time,torch,original,additional
def backend(tag, payload):
    return additional if tag in payload['new'] else original

def timer(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter_ns()-start)/1e6
