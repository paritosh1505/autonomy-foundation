import numpy as np
import csv
from datetime import timedelta, datetime
import pandas as pd
import matplotlib.pyplot as plt

ref_lat = 6.78
ref_lon = 93.825
meter_per_degree_lat = 111320  # 1 degree= 111320 meter
meter_per_degree_lon = 111320 * np.cos(np.radians(ref_lat))


def create_gps_log(data_points, filename):
    # indira point

    waypoint = [
        (0, 0, 0),  # ground
        (0, 0, 20),  # takeoff to 20m
        (50, 0, 20),  # fly north 50m
        (50, 50, 20),  # fly east 50m
        (0, 50, 20),  # fly south 50m
        (0, 0, 20),  # fly west 50m (back to start)
        (0, 0, 0),  # land
    ]
    base_time = datetime(2026, 6, 20, 10, 0, 0)
    all_point = []
    steps = data_points // len(waypoint)
    for i in range(len(waypoint) - 1):
        for j in range(steps):
            rate = j / steps
            x = waypoint[i][0] + rate * (waypoint[i + 1][0] - waypoint[i][0])
            y = waypoint[i][1] + rate * (waypoint[i + 1][1] - waypoint[i][1])
            z = waypoint[i][2] + rate * (waypoint[i + 1][2] - waypoint[i][2])
            all_point.append([x, y, z])

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["timestamp", "lat_val", "long_val", "altitude", "gps_fix", "satellite"]
        )
        for i, (x, y, z) in enumerate(all_point):
            noise_lat = np.random.normal(0, 2 / meter_per_degree_lat)
            noise_long = np.random.normal(0, 2 / meter_per_degree_lon)
            x_lat = ref_lat + (x / meter_per_degree_lat) + noise_lat
            y_lon = ref_lon + (y / meter_per_degree_lon) + noise_long

            if x > 55 and x < 65:
                gps_fix = False
            else:
                gps_fix = True

            alt = z + np.random.normal(0, z)
            satellite = np.random.randint(1, 12)
            ts = base_time + timedelta(seconds=i * 5)
            writer.writerow([ts, x_lat, y_lon, alt, gps_fix, satellite])


create_gps_log(200, "gps_log.csv")


def latlon_to_meter(ref_lat, ref_lon, x, y):
    x = (x - ref_lat) * meter_per_degree_lat
    y = (y - ref_lon) * meter_per_degree_lon
    return x, y


def compute_statistics(df):
    dx = np.diff(df["x_meter"].values)
    dy = np.diff(df["y_meter"].values)
    dz = np.diff(df["altitude"].values)
    segment_distances = np.sqrt(dx**2 + dy**2 + dz**2)
    total_distance = np.sum(segment_distances)

    # Flight time (assuming 0.5s between points)
    flight_time_s = len(df) * 0.5

    # GPS fix loss events
    fix_changes = df["gps_fix"].diff()
    fix_losses = (fix_changes == -1).sum()
    # Correction: gps_fix is bool, diff on bool needs int conversion
    df["gps_fix_int"] = df["gps_fix"].astype(int)
    fix_changes = df["gps_fix_int"].diff()
    fix_losses = (fix_changes < 0).sum()

    # Altitude stats (only when flying — alt > 1m)
    flying = df[df["altitude"] > 1.0]

    print("\n=== FLIGHT STATISTICS ===")
    print(f"Total GPS points:    {len(df)}")
    print(
        f"Flight duration:     {flight_time_s:.1f} seconds "
        f"({flight_time_s / 60:.1f} minutes)"
    )
    print(f"Total distance:      {total_distance:.1f} meters")
    print(f"Average speed:       {total_distance / flight_time_s:.2f} m/s")
    print(f"Max altitude:        {df['altitude'].max():.1f} m")
    print(f"Avg altitude (flying):{flying['altitude'].mean():.1f} m")
    print(f"GPS fix losses:      {fix_losses}")
    print(f"Points without fix:  {(~df['gps_fix']).sum()}")


def plot_trajectory(df):
    fig = plt.figure(figsize=(15, 5))

    # 2D top-down view
    ax1 = fig.add_subplot(131)
    fix_mask = df["gps_fix"]
    ax1.plot(df["x_meter"], df["y_meter"], "b-", alpha=0.5, linewidth=0.8)
    ax1.scatter(
        df.loc[fix_mask, "x_meter"],
        df.loc[fix_mask, "y_meter"],
        c="blue",
        s=2,
        alpha=0.3,
        label="GPS fix",
    )
    ax1.scatter(
        df.loc[~fix_mask, "x_meter"],
        df.loc[~fix_mask, "y_meter"],
        c="red",
        s=10,
        label="No GPS fix",
    )
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.set_title("Top-Down View")
    ax1.legend()
    ax1.grid(True)
    ax1.set_aspect("equal")

    # Altitude over time
    ax2 = fig.add_subplot(132)
    t = np.arange(len(df)) * 0.5
    ax2.plot(t, df["altitude"], "g-", linewidth=1)
    ax2.fill_between(t, df["altitude"], alpha=0.3, color="green")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Altitude (m)")
    ax2.set_title("Altitude Profile")
    ax2.grid(True)

    # 3D trajectory
    ax3 = fig.add_subplot(133, projection="3d")
    scatter = ax3.scatter(
        df["x_meter"],
        df["y_meter"],
        df["altitude"],
        c=df["altitude"],
        cmap="viridis",
        s=2,
    )
    ax3.set_xlabel("East (m)")
    ax3.set_ylabel("North (m)")
    ax3.set_zlabel("Alt (m)")
    ax3.set_title("3D Trajectory")
    plt.colorbar(scatter, ax=ax3, label="Altitude (m)")

    plt.tight_layout()
    plt.savefig("gps_trajectory.png", dpi=150)
    print("\nSaved: gps_trajectory.png")


def load_and_convert(filename):
    df = pd.read_csv(filename)
    df["lat_val"] = df["lat_val"].astype(float)
    df["long_val"] = df["long_val"].astype(float)
    df["altitude"] = df["altitude"].astype(float)
    # df["gps_fix"] = df["gps_fix"].map({"True": True, "False": False})
    x_list = []
    y_list = []
    for _, row in df.iterrows():
        x, y = latlon_to_meter(
            df["lat_val"].iloc[0],
            df["long_val"].iloc[0],
            row["lat_val"],
            row["long_val"],
        )
        x_list.append(x)
        y_list.append(y)

    df["x_meter"] = x_list
    df["y_meter"] = y_list
    return df


if __name__ == "__main__":
    df = load_and_convert("gps_log.csv")
    compute_statistics(df)
    plot_trajectory(df)
