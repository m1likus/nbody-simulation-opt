import rebound
import numpy as np
import csv
import sys
import os


G_NEWTON = 6.67430e-11


def generate_reference(positions, masses, filepath):
    """
    positions: (N, 3) array
    masses:    (N,)   array
    """
    sim = rebound.Simulation()
    sim.G = G_NEWTON
    sim.integrator = "ias15"

    for i in range(len(masses)):
        sim.add(m=masses[i],
                x=positions[i, 0],
                y=positions[i, 1],
                z=positions[i, 2])

    sim.integrate(sim.t + 1e-10)

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'x', 'y', 'z', 'mass', 'ax', 'ay', 'az'])
        for i, p in enumerate(sim.particles):
            writer.writerow([
                i,
                repr(float(positions[i, 0])), repr(float(positions[i, 1])), repr(float(positions[i, 2])),
                repr(float(masses[i])),
                repr(float(p.ax)), repr(float(p.ay)), repr(float(p.az)),
            ])
        print(f" {os.path.basename(filepath):30s} N={len(masses)}")

# Configures generation

def two_body():
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mass = np.array([1.0, 2.0])
    return pos, mass


def collinear_3():
    pos = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mass = np.array([1.0, 1.0, 1.0])
    return pos, mass


def uniform_cube(n, seed=42):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n, 3))
    mass = rng.uniform(0.5, 2.0, n)
    return pos, mass


def plummer(n, seed=42, a=0.5):
    """Plummer sphere: a central concentration, a standard for N-body tests."""
    rng = np.random.default_rng(seed)
    # Radii based on the inverse Plummer distribution function
    u = rng.uniform(0.001, 1.0, n)
    r = a / np.sqrt(u**(-2/3) - 1.0)
    # Random directions
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2*np.pi, n)
    x = r * sin_t * np.cos(phi)
    y = r * sin_t * np.sin(phi)
    z = r * cos_t
    pos = np.column_stack([x, y, z])
    mass = np.full(n, 1.0 / n)  # unit total mass
    return pos, mass


def two_clusters(n_each=500, seed=42):
    """Two dense groups at a distance of 10 — checking discovery criteria."""
    rng = np.random.default_rng(seed)
    c1 = rng.normal(0.0, 0.1, (n_each, 3))
    c2 = rng.normal(10.0, 0.1, (n_each, 3))
    pos = np.vstack([c1, c2])
    mass = rng.uniform(0.5, 2.0, 2 * n_each)
    return pos, mass


def hierarchical_8(n_each=125, seed=42):
    """8 subclusters at the vertices of a cube — a test of tree depth."""
    rng = np.random.default_rng(seed)
    offsets = np.array([[x, y, z]
                        for x in (-5, 5) for y in (-5, 5) for z in (-5, 5)])
    pos = np.vstack([rng.normal(o, 0.2, (n_each, 3)) for o in offsets])
    mass = rng.uniform(0.5, 2.0, 8 * n_each)
    return pos, mass


def near_collision():
    """Two nearly coincident particles — a test of softening."""
    pos = np.array([[0.0, 0.0, 0.0], [1e-6, 0.0, 0.0]])
    mass = np.array([1.0, 1.0])
    return pos, mass


def plane_z0(n=200, seed=42):
    """All particles in the z=0 plane — a degenerate bounding box."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack([rng.uniform(-1, 1, n),
                           rng.uniform(-1, 1, n),
                           np.zeros(n)])
    mass = rng.uniform(0.5, 2.0, n)
    return pos, mass


def line_x(n=100, seed=42):
    """Everything lying on the X-axis is an even more degenerate case."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack([rng.uniform(-1, 1, n),
                           np.zeros(n),
                           np.zeros(n)])
    mass = rng.uniform(0.5, 2.0, n)
    return pos, mass


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "test_data"
    os.makedirs(out_dir, exist_ok=True)

    cases = {
        "two_body":        two_body(),
        "collinear_3":     collinear_3(),
        "near_collision":  near_collision(),
        "plane_z0":        plane_z0(),
        "line_x":          line_x(),
        "uniform_100":     uniform_cube(100),
        "uniform_1000":    uniform_cube(1000),
        "uniform_10000":   uniform_cube(10000),
        "plummer_100":     plummer(100),
        "plummer_1000":    plummer(1000),
        "plummer_10000":   plummer(10000),
        "two_clusters":    two_clusters(),
        "hierarchical_8":  hierarchical_8(),
    }

    print("Generating reference data:")
    for name, (pos, mass) in cases.items():
        generate_reference(pos, mass, os.path.join(out_dir, f"ref_{name}.csv"))

    print(f"\nDone. {len(cases)} files in: {out_dir}")


if __name__ == "__main__":
    main()
