import numpy as np
import matplotlib.pyplot as plt

# ---------- Utility: Triangular Membership Function ----------
def trimf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    elif x == b:
        return 1.0
    elif x < b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

# ---------- Define Fuzzy Sets ----------
def err_neg(x): return trimf(x, -30, -30, 0)
def err_zero(x): return trimf(x, -10, 0, 10)
def err_pos(x): return trimf(x, 0, 30, 30)

def derr_neg(x): return trimf(x, -10, -10, 0)
def derr_zero(x): return trimf(x, -3, 0, 3)
def derr_pos(x): return trimf(x, 0, 10, 10)

# ---------- Output Fuzzy Sets ----------
def u_sn(x): return trimf(x, -20, -20, -10)
def u_wn(x): return trimf(x, -15, -7, 0)
def u_z(x):  return trimf(x, -3, 0, 3)
def u_wp(x): return trimf(x, 0, 7, 15)
def u_sp(x): return trimf(x, 10, 20, 20)

# ---------- Rule Evaluation ----------
def evaluate_rules(e_val, de_val):
    e_neg = err_neg(e_val); e_zero = err_zero(e_val); e_pos = err_pos(e_val)
    de_neg = derr_neg(de_val); de_zero = derr_zero(de_val); de_pos = derr_pos(de_val)

    fired = []
    fired.append((min(e_neg, de_neg), u_sn))
    fired.append((min(e_neg, de_zero), u_wn))
    fired.append((min(e_neg, de_pos), u_z))

    fired.append((min(e_zero, de_neg), u_wn))
    fired.append((min(e_zero, de_zero), u_z))
    fired.append((min(e_zero, de_pos), u_wp))

    fired.append((min(e_pos, de_neg), u_z))
    fired.append((min(e_pos, de_zero), u_wp))
    fired.append((min(e_pos, de_pos), u_sp))

    return fired

# ---------- Aggregate + Defuzzify ----------
def aggregate(fired, u_univ):
    agg = np.zeros_like(u_univ)
    for strength, mf_func in fired:
        if strength <= 0: continue
        vals = np.array([min(strength, mf_func(u)) for u in u_univ])
        agg = np.maximum(agg, vals)
    return agg

def defuzz_centroid(mf_vals, u_univ):
    num = np.sum(mf_vals * u_univ)
    den = np.sum(mf_vals)
    return 0.0 if den == 0 else num / den

# ---------- Main Simulation (Interactive) ----------
print("🤖 Fuzzy Logic Robotic Arm Simulation")
print("--------------------------------------")
target_angle = float(input("Enter target angle (e.g., 45, 90, 120): "))
gain = float(input("Enter control gain (default 0.05 recommended): ") or 0.05)
dt = float(input("Enter time step (default 0.1 recommended): ") or 0.1)

u_universe = np.linspace(-20, 20, 401)
cur_angle = 0.0
prev_error = target_angle - cur_angle
max_steps = 400
control_sat = 20.0

time_hist, angle_hist, control_hist = [], [], []

print("\n🟢 Simulation running...\n")

for step in range(max_steps):
    e = target_angle - cur_angle
    de = (e - prev_error) / dt

    fired = evaluate_rules(e, de)
    agg = aggregate(fired, u_universe)
    u_out = defuzz_centroid(agg, u_universe)

    # Saturate control signal
    u_out = max(min(u_out, control_sat), -control_sat)
    cur_angle += gain * u_out * dt

    # Record data
    time_hist.append(step * dt)
    angle_hist.append(cur_angle)
    control_hist.append(u_out)

    prev_error = e

    if step % 10 == 0:
        print(f"Step {step:3d}: Angle={cur_angle:.2f}°, Error={e:.2f}, Control={u_out:.2f}")

    if abs(e) < 0.2 and abs(de) < 0.5:
        print(f"\n✅ Arm stabilized at step {step}, final angle ≈ {cur_angle:.2f}°")
        break

# ---------- Visualization ----------
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(time_hist, angle_hist, label='Arm Angle', color='blue')
plt.axhline(target_angle, linestyle='--', color='red', label='Target Angle')
plt.xlabel('Time (s)'); plt.ylabel('Angle (°)'); plt.title('Angle vs Time'); plt.legend(); plt.grid()

plt.subplot(1,2,2)
plt.plot(time_hist, control_hist, label='Control Signal', color='green')
plt.xlabel('Time (s)'); plt.ylabel('Control Output'); plt.title('Control vs Time'); plt.legend(); plt.grid()

plt.tight_layout()
plt.show()

print("\n🎯 Simulation complete!")
