from run import solve,grid,plan
import math
for m,b in grid():
    calls=[]
    def velocity(z,t):
        calls.append(t)
        return 2.
    assert abs(solve(velocity,1.,m,b)-3)<1e-9
    assert len(calls)==b and min(calls)>=0 and max(calls)<=1
    if m in ('Early','Middle','Late'):
        assert plan(m,b).count('M')==b//4
for m in ('Euler','Midpoint','Heun'):
    errors=[abs(solve(lambda z,t:z,1.,m,b)-math.e) for b in (16,32)]
    assert (1.8 if m=='Euler' else 3.5)<errors[0]/errors[1]<(2.1 if m=='Euler' else 4.1)
print('27 schedules and convergence checks passed')
