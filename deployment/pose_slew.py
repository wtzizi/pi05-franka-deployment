"""Bound speed and acceleration of base-frame position/orientation references."""
import numpy as np
from scipy.spatial.transform import Rotation

def bounded_vector(vector, limit):
    norm=float(np.linalg.norm(vector))
    return vector if norm<=limit else vector*(limit/norm)

class PoseSlew:
    def __init__(self, pose):
        self.pose=np.asarray(pose,dtype=float).copy()
        self.velocity=np.zeros(3)
        self.omega=np.zeros(3)
    def step(self, goal, dt, speed=.010, acceleration=.020, angular_speed=.05, angular_acceleration=.1, response_gain=2.):
        if not (np.isfinite(speed) and speed > 0
                and np.isfinite(acceleration) and acceleration > 0
                and 0 < angular_speed <= .05 and 0 < angular_acceleration <= .1):
            raise ValueError("reference limits outside configured engineering range")
        if not np.isfinite(response_gain) or not 0 < response_gain <= 8:
            raise ValueError("response gain must be within (0, 8]")
        if not 0<dt<=.1:
            raise ValueError("reference update interval invalid")
        goal=np.asarray(goal,dtype=float)
        if goal.shape!=(7,) or not np.isfinite(goal).all():
            raise ValueError("invalid reference pose")
        desired_velocity=bounded_vector(response_gain*(goal[:3]-self.pose[:3]),speed)
        self.velocity+=bounded_vector(desired_velocity-self.velocity,acceleration*dt)
        self.pose[:3]+=self.velocity*dt
        current=Rotation.from_quat(self.pose[[4,5,6,3]])
        target=Rotation.from_quat(goal[[4,5,6,3]])
        desired_omega=bounded_vector(2*(target*current.inv()).as_rotvec(),angular_speed)
        self.omega+=bounded_vector(desired_omega-self.omega,angular_acceleration*dt)
        q=(Rotation.from_rotvec(self.omega*dt)*current).as_quat()
        self.pose[3:]=q[[3,0,1,2]]
        return self.pose.copy()

    def velocity_step(self, goal, dt, speed=.010, angular_speed=.05):
        """Direct velocity clipping, with no acceleration or easing filter."""
        if not (0 < dt <= .1 and np.isfinite(speed) and speed > 0 and 0 < angular_speed <= .05):
            raise ValueError("invalid velocity-only limits")
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (7,) or not np.isfinite(goal).all():
            raise ValueError("invalid reference pose")
        self.pose[:3] += bounded_vector(goal[:3]-self.pose[:3], speed*dt)
        current = Rotation.from_quat(self.pose[[4,5,6,3]])
        target = Rotation.from_quat(goal[[4,5,6,3]])
        delta = bounded_vector((target*current.inv()).as_rotvec(), angular_speed*dt)
        q = (Rotation.from_rotvec(delta)*current).as_quat()
        self.pose[3:] = q[[3,0,1,2]]
        return self.pose.copy()
