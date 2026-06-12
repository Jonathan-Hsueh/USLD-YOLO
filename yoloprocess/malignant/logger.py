import time
import functools

# Write a python decorator that logs the execution time of a function, which is useful for AI

def timing_decorator(func): 
    @functools.wraps(func)
    def wrapper(*args, **kwargs): 
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Function {func.__name__} executed in {end_time - start_time:.4f} seconds")
        
        return result
    return wrapper

# Runtime = O(4^n / sqrt(n))
@timing_decorator
def generate_parenthesis(num_open):
    
    def generate(out, cur, open, n):
        if (len(cur) == 2 * n):
            out.append(cur)
            return
        
        if (open < n and len(cur) < 2 * n):
            generate(out, cur + "(", open + 1, n)
        
        if (len(cur) - open < open and len(cur) > 0):
            generate(out, cur + ")", open, n)
        
    
    output = []
    generate(output, "", 0, num_open)
    
    return output

