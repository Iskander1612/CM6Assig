import numpy as np

# 1. Метод Пикара
def picard(f, x0, y0, x_end, n_points=50, iterations=4):
    h = (x_end - x0) / n_points
    x = np.linspace(x0, x_end, n_points)
    y = np.full(n_points, y0)
    
    for _ in range(iterations):
        y_new = np.zeros(n_points)
        y_new[0] = y0
        for i in range(1, n_points):
            integral = 0
            for j in range(i):
                f_left = f(x[j], y[j])
                f_right = f(x[j+1], y[j+1])
                integral += (f_left + f_right) * h / 2
            y_new[i] = y0 + integral
        y = y_new  
    return x, y


# 2. Метод Тейлора
def taylor(f, df_dx, df_dy, x0, y0, x_end, h):
    n = int((x_end - x0) / h)
    x = np.linspace(x0, x_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    
    for i in range(n):
        y1 = f(x[i], y[i])
        y2 = df_dx(x[i], y[i]) + df_dy(x[i], y[i]) * y1
        y[i + 1] = y[i] + h * y1 + h**2 * y2 / 2
    
    return x, y


# 3. Метод Эйлера
def euler(f, x0, y0, x_end, h):
    n = int((x_end - x0) / h)
    x = np.linspace(x0, x_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    
    for i in range(n):
        y[i + 1] = y[i] + h * f(x[i], y[i])
    
    return x, y


# 4. Модифицированный метод Эйлера
def modified_euler(f, x0, y0, x_end, h):
    n = int((x_end - x0) / h)
    x = np.linspace(x0, x_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    
    for i in range(n):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h, y[i] + h * k1)
        y[i + 1] = y[i] + h * (k1 + k2) / 2
    
    return x, y


# 5. Метод Рунге-Кутты 4-го порядка
def rk4(f, x0, y0, x_end, h):
    n = int((x_end - x0) / h)
    x = np.linspace(x0, x_end, n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    
    for i in range(n):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h/2, y[i] + h*k1/2)
        k3 = f(x[i] + h/2, y[i] + h*k2/2)
        k4 = f(x[i] + h, y[i] + h*k3)
        y[i + 1] = y[i] + h * (k1 + 2*k2 + 2*k3 + k4) / 6
    
    return x, y



if __name__ == "__main__":
    f = lambda x, y: x + y
    df_dx = lambda x, y: 1
    df_dy = lambda x, y: 1
    
    x0, y0, x_end, h = 0, 1, 1, 0.1
    
    x1, y1 = picard(f, x0, y0, x_end)
    x2, y2 = taylor(f, df_dx, df_dy, x0, y0, x_end, h)
    x3, y3 = euler(f, x0, y0, x_end, h)
    x4, y4 = modified_euler(f, x0, y0, x_end, h)
    x5, y5 = rk4(f, x0, y0, x_end, h)
    
    print(f"Значения в x = {x_end}:")
    print(f"Picard: {y1[-1]:.6f}")
    print(f"Taylor: {y2[-1]:.6f}")
    print(f"Euler: {y3[-1]:.6f}")
    print(f"Modified Euler: {y4[-1]:.6f}")
    print(f"RK4: {y5[-1]:.6f}")
    print(f"Точное: {2*np.exp(1) - 2:.6f}")
