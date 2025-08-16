"""
Jiheon Lee

This is a numerical simulation of Landau-Lifshitz-Gilbert equation of 
magnetization dynamics
"""

import matplotlib.pyplot as plt
import numpy as np

import matplotlib.animation as animation

## Sphere
sptheta = np.linspace(0, 2 * np.pi, 100)
spphi = np.linspace(0, np.pi, 50)
sptheta, spphi = np.meshgrid(sptheta, spphi)
r = 1

spx = r * np.sin(spphi) * np.cos(sptheta)
spy = r * np.sin(spphi) * np.sin(sptheta)
spz = r * np.cos(spphi)

## Plot configuration
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(spx, spy, spz, cmap='binary', alpha=0.3)
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Landau-Lifshitz-Gilbert Simulation')
ax.set_box_aspect((1, 1, 1))

## Initial Values
# Magnetic Characteristics
gamma = 2.211 * 1e5
Ms = 8 * 1e5
alpha = 0.3
lamb = 2 * gamma / alpha ** 2
A = 1/(1 + alpha ** 2)

# Time
N = 400
dtau = 1/N
T = 1
tau = np.linspace(0, T, N)
t = tau / (gamma * Ms)

# Spin
mtheta0 = 0
mphi0 = np.pi / 4
mr = 1

def sph_to_cart(r, theta, phi): 
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    return x, y, z

mx, my, mz = sph_to_cart(mr, mtheta0, mphi0)

Q = ax.quiver(0, 0, 0, mx, my, mz, linewidths = 3, colors = 'r', label="$\hat{M}$", arrow_length_ratio = 0.1)

# Effective Field
hthetalist = np.pi * np.sin(3*np.pi*tau)/4
hphilist = np.pi * np.sin(4*np.pi*tau) / 4
hr = 50
heffx, heffy, heffz = sph_to_cart(hr, hthetalist[0], hphilist[0])

H = ax.quiver(0, 0, 0, heffx/hr, heffy/hr, heffz/hr, linewidths = 3, colors = 'b', label="$\hat{h}_{eff}$", arrow_length_ratio = 0.1)

ax.legend()

## RK5
def mcrossheff(mx, my, mz):
    global heffx, heffy, heffz
    return my * heffz - mz * heffy, - (mx * heffz - mz * heffx), mx * heffy - my * heffx
    
def F(mx, my, mz):
    mcrossheffx, mcrossheffy, mcrossheffz = mcrossheff(mx, my, mz)
    cons = 1 - (mx**2 + my**2 + mz**2)
    dmxdt = A * (cons - mcrossheffx - alpha * (my * mcrossheffz - mz * mcrossheffy))
    dmydt = A * (cons - mcrossheffy + alpha * (mx * mcrossheffz - mz * mcrossheffx))
    dmzdt = A * (cons - mcrossheffz - alpha * (mx * mcrossheffy - my * mcrossheffx))
    return dmxdt, dmydt, dmzdt
    
def RK5(mx, my, mz):
    global dtau
    k1x, k1y, k1z = F(mx, my, mz)
    k2x, k2y, k2z = F(mx + dtau * 0.5 * k1x, my + dtau * 0.5 * k1y, mz + dtau * 0.5 * k1z)
    k3x, k3y, k3z = F(mx + dtau * 0.5 * k2x, my + dtau * 0.5 * k2y, mz + dtau * 0.5 * k2z)
    k4x, k4y, k4z = F(mx + dtau * k3x, my + dtau * k3y, mz + dtau * k3z)
    mxp1 = mx + dtau * (1/6 * k1x + 1/3 * k2x + 1/3 * k3x + 1/6 * k4x)
    myp1 = my + dtau * (1/6 * k1y + 1/3 * k2y + 1/3 * k3y + 1/6 * k4y)
    mzp1 = mz + dtau * (1/6 * k1z + 1/3 * k2z + 1/3 * k3z + 1/6 * k4z)
    return mxp1, myp1, mzp1
    

tracex = [mx]
tracey = [my]
tracez = [mz]

## Animation Configuration
def update(frame):
    global Q
    global H
    global mx, my, mz, heffx, heffy, heffz
    mx, my, mz = RK5(mx, my, mz)
    tracex.append(mx)
    tracey.append(my)
    tracez.append(mz)
    heffx, heffy, heffz = sph_to_cart(hr, hthetalist[frame], hphilist[frame])
    H.remove()
    Q.remove()
    ax.plot(tracex[-2:], tracey[-2:], tracez[-2:], 'r:', linewidth=1.3)
    ax.set_title('Landau-Lifshitz-Gilbert Simulation\n$t={:.2E}$'.format(t[frame]))
    H = ax.quiver(0, 0, 0, heffx/hr, heffy/hr, heffz/hr, linewidths = 3, colors = 'b', arrow_length_ratio = 0.1)
    Q = ax.quiver(0, 0, 0, mx, my, mz, linewidths = 3, colors = 'r', arrow_length_ratio = 0.1)
    
anim = animation.FuncAnimation(fig=fig, func=update, frames=N, interval=100)
writergif = animation.PillowWriter(fps=30)
anim.save('oscillating.gif',writer=writergif, dpi=100)

