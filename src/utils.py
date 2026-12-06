# src/utils.py

import numpy as np
import time
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from IPython.display import clear_output, display


def simulate_pid(pid, setpoint, estado_inicial, t_eval, dinamics):
    n = len(t_eval)
    estados = np.zeros((n, 3))
    thetas_ref = np.zeros(n)
    estados[0] = estado_inicial
    for i in range(1, n):
        x = estados[i-1, 0]
        theta_ref = pid.compute(setpoint, x)
        thetas_ref[i] = theta_ref
        sol = solve_ivp(
            lambda t, y: dinamics(y, theta_ref),
            [t_eval[i-1], t_eval[i]],
            estados[i-1],
            method='RK45',
            t_eval=[t_eval[i]]
        )
        estados[i] = sol.y[:, -1]
    return estados, thetas_ref


def plot_results(t_eval, estados_pid, setpoint, thetas_ref_pid):
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(t_eval, estados_pid[:, 0], color='tab:blue', label='x(t)')
    axs[0].axhline(setpoint, color='tab:red', ls='--', label=f'setpoint = {setpoint} m')
    axs[0].set_ylabel('Posición x (m)')
    axs[0].legend(); axs[0].grid(True)

    axs[1].plot(t_eval, estados_pid[:, 1], color='tab:orange')
    axs[1].set_ylabel('Velocidad (m/s)')
    axs[1].grid(True)

    axs[2].plot(t_eval, np.rad2deg(estados_pid[:, 2]), color='tab:green', label='θ real')
    axs[2].plot(t_eval, np.rad2deg(thetas_ref_pid), color='tab:purple', ls='--', label='θ ref')
    axs[2].set_ylabel('Ángulo (°)')
    axs[2].set_xlabel('Tiempo (s)')
    axs[2].legend(); axs[2].grid(True)

    plt.suptitle('Ball and Beam con control PID')
    plt.tight_layout()
    plt.show()

    return True


def draw_system(x, theta, setpoint, ax, L=0.5, t=None, x_dot=None):
  
    ax.clear()
    ax.set_xlim(-L/2 - 0.1, L/2 + 0.1)
    ax.set_ylim(-0.18, 0.18)
    ax.set_aspect('equal')
    ax.axis('off')

    # Viga rotada
    x_left  = -L/2 * np.cos(theta)
    y_left  = -L/2 * np.sin(theta)
    x_right =  L/2 * np.cos(theta)
    y_right =  L/2 * np.sin(theta)
    ax.plot([x_left, x_right], [y_left, y_right], 'k-', lw=5, zorder=2)

    # Pivote
    ax.plot(0, 0, 'ko', ms=10, zorder=3)

    # Bola
    bx = x * np.cos(theta)
    by = x * np.sin(theta)
    ax.add_patch(Circle((bx, by), radius=0.013, color='tab:red', zorder=4))

    # Setpoint (marcado sobre la viga)
    sx = setpoint * np.cos(theta)
    sy = setpoint * np.sin(theta)
    ax.plot(sx, sy, 'gx', ms=14, mew=3, zorder=5)

    # Etiquetas
    ax.text(-L/2 - 0.08, 0.14, f'x = {x:+.3f} m', fontsize=10)
    ax.text(-L/2 - 0.08, 0.10, f'θ = {np.rad2deg(theta):+.1f}°', fontsize=10)
    if x_dot is not None:
        ax.text(-L/2 - 0.08, 0.06, f'v = {x_dot:+.3f} m/s', fontsize=10)
    if t is not None:
        ax.set_title(f't = {t:.2f} s', fontsize=12)

    return True


def animate_results(t_eval, estados_pid, setpoint):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    step = 5  # dibujar 1 de cada 5 pasos para ir más rápido

    for i in range(0, len(t_eval), step):
        draw_system(
            x=estados_pid[i, 0],
            theta=estados_pid[i, 2],
            setpoint=setpoint,
            ax=ax,
            t=t_eval[i],
            x_dot=estados_pid[i, 1]
        )
        clear_output(wait=True)
        display(fig)
        time.sleep(0.02)

    plt.close(fig)  # cerrar la figura viva al terminar
    return True


def evaluate_pid(pid, t_eval, setpoint, estado_inicial, dinamics):
    pid.integral = 0.0
    pid.error_prev = 0.0
    if hasattr(pid, 'derivative_filt'):
        del pid.derivative_filt

    n = len(t_eval)
    estados = np.zeros((n, 3))
    thetas_ref = np.zeros(n)
    estados[0] = estado_inicial

    for i in range(1, n):
        x = estados[i-1, 0]
        theta_ref = pid.compute(setpoint, x)
        thetas_ref[i] = theta_ref
        sol = solve_ivp(
            lambda t, y: dinamics(y, theta_ref),
            [t_eval[i-1], t_eval[i]],
            estados[i-1],
            method='RK45',
            t_eval=[t_eval[i]]
        )
        estados[i] = sol.y[:, -1]

    x = estados[:, 0]
    error_permanente = abs(x[-1] - setpoint)
    sobreoscilacion = max(0, (x.max() - setpoint)) if setpoint > x[0] else max(0, (setpoint - x.min()))
    dentro = np.abs(x - setpoint) < 0.01  # banda del 1 cm
    if dentro.any():
        idx = np.argmax(dentro)
        tiempo_establecimiento = t_eval[idx] if dentro[idx:].all() else np.inf
    else:
        tiempo_establecimiento = np.inf
    esfuerzo = np.sum(np.abs(thetas_ref)) * pid.dt

    return tiempo_establecimiento, sobreoscilacion, error_permanente, esfuerzo