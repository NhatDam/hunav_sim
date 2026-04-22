import numpy as np
import math
import rclpy
from hunav_msgs.msg import Agents
from hunav_msgs.msg import Agent
from geometry_msgs.msg import Pose
from hunav_evaluator.sfm import SFM
from typing import List, Tuple
from angles import normalize_angle, shortest_angular_distance
from enum import Enum

# Teaching Robot Navigation Behaviors to Optimal RRT Planners
# Noé Pérez-Higueras, Fernando Caballero & Luis Merino


class SpaceType(Enum):
    INTIMATE = 0
    PERSONAL = 1
    SOCIAL = 2
    PUBLIC = 3


def indicator_function_space(norm: float, space_type: SpaceType) -> bool:
    """
    Determines if the distance norm falls within the specified space type.

    Args:
        norm (float): The distance norm to evaluate.
        space_type (SpaceType): The type of space to check against.

    Returns:
        bool: True if the norm is within the specified space type, False otherwise.
    """
    match space_type:
        case SpaceType.INTIMATE:
            return norm < 0.45
        case SpaceType.PERSONAL:
            return 0.45 <= norm < 1.2
        case SpaceType.SOCIAL:
            return 1.2 <= norm < 3.6
        case SpaceType.PUBLIC:
            return norm >= 3.6
    return False


def euclidean_distance(pose: Pose, pose1: Pose):
    return math.sqrt(
        (pose.position.x - pose1.position.x) ** 2
        + (pose.position.y - pose1.position.y) ** 2
    )


def agent_distance(agent: Agent, agent1: Agent):
    return (
        euclidean_distance(agent.position, agent1.position)
        - agent.radius
        - agent1.radius
    )


def _has_agents(agents: List[Agents]) -> bool:
    """Returns True if any timestep has at least one agent."""
    return any(len(a.agents) > 0 for a in agents)


def get_group_center(agents_i: List[Agent], group_id: int, distance: float) -> Pose:
    """
    Computes the center of a group of agents at a specified distance from their current positions.
    Args:
        agents_i (List[Agent]): List of agents in the current time step.
        group_id (int): The group ID to filter agents.
        distance (float): The distance from the agent's position to compute the center.
    Returns:
        Pose: The computed center pose of the group at the specified distance.
    """
    if len(agents_i) == 0:
        raise ValueError("No agents found in the provided list.")
    group = []
    for agent in agents_i:
        if agent.group_id == group_id:
            pose = Pose()
            pose.position.x = agent.position.position.x + (
                distance * math.cos(agent.yaw)
            )
            pose.position.y = agent.position.position.y + (
                distance * math.sin(agent.yaw)
            )
            group.append(pose)

    interaction_center = Pose()
    for p in group:
        interaction_center.position.x += p.position.x
        interaction_center.position.y += p.position.y

    interaction_center.position.x = float(interaction_center.position.x / len(group))
    interaction_center.position.y = float(interaction_center.position.y / len(group))
    return interaction_center


def get_time_stamps(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """
    Extracts the time stamps from the agents and computes the time difference
    from the first agent's time stamp.
    Args:
        agents (List[Agents]): List of Agents messages containing the time stamps.
        robot (List[Agent]): List of Agent messages representing the robot's state.
    Returns:
        List[float]: A list of time differences in seconds from the first agent's time stamp.
    """
    time_list = []
    t0 = rclpy.time.Time.from_msg(agents[0].header.stamp)
    for a in agents:
        t = rclpy.time.Time.from_msg(a.header.stamp)
        dur = (t - t0).to_msg()
        s = float(dur.sec + dur.nanosec / 1e9)
        time_list.append(s)
    return time_list


def total_time(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """
    Computes the total time taken to reach the goal by the robot.
    Args:
        agents (List[Agents]): List of Agents messages containing the time stamps.
        robot (List[Agent]): List of Agent messages representing the robot's state.
    Returns:
        List[float]: A list containing the total time in seconds.
    """
    t2 = rclpy.time.Time.from_msg(agents[len(agents) - 1].header.stamp)
    t1 = rclpy.time.Time.from_msg(agents[0].header.stamp)
    dur = t2 - t1
    secs = dur.nanoseconds / 1e9
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Time_to_reach_goal computed: {secs:.2f} secs"
    )
    return [secs]


def robot_path_length(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """
    Computes the total path length traveled by the robot.
    Args:
        agents (List[Agents]): List of Agents messages containing the robot's state.
        robot (List[Agent]): List of Agent messages representing the robot's state.
    Returns:
        List[float]: A list containing the total path length in meters.
    """
    path_length = 0.0
    for i in range(len(robot) - 1):
        path_length += euclidean_distance(robot[i + 1].position, robot[i].position)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Path_length computed: {path_length:.2f} m"
    )
    return [path_length]


def cumulative_heading_changes(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """
    Computes the cumulative heading changes of the robot.
    Args:
        agents (List[Agents]): List of Agents messages containing the robot's state.
        robot (List[Agent]): List of Agent messages representing the robot's state.
    Returns:
        List[float]: A list containing the cumulative heading changes in radians.
    """
    chc_list = [0.0]
    chc = 0
    for i in range(len(robot) - 1):
        norm = abs(shortest_angular_distance(robot[i].yaw, robot[i + 1].yaw))
        chc += norm
        chc_list.append(norm)

    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Cumulative_heading_changes: {chc:.2f} rads"
    )
    return [chc, chc_list]


def avg_closest_person(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians present
    if not _has_agents(agents):
        rclpy.logging.get_logger("hunav_evaluator").warn(
            "avg_closest_person: no agents present, returning N/A"
        )
        return [float('nan'), []]

    min_dist_list = []
    avg_dist = 0
    for i in range(len(robot)):
        min_dist = np.inf
        for agent in agents[i].agents:
            d = agent_distance(robot[i], agent)
            min_dist = max(min(min_dist, d), 0.0)
        if len(agents[i].agents) > 0:
            avg_dist += min_dist
            min_dist_list.append(min_dist)

    avg_dist = avg_dist / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_closest_person: {avg_dist:.2f} m"
    )
    return [avg_dist, min_dist_list]


def minimum_distance_to_people(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians present
    if not _has_agents(agents):
        rclpy.logging.get_logger("hunav_evaluator").warn(
            "minimum_distance_to_people: no agents present, returning inf"
        )
        return [float('inf')]

    min_distance = list()
    for i in range(len(robot)):
        for agent in agents[i].agents:
            d = agent_distance(robot[i], agent)
            min_distance.append(max(d, 0.0))

    if not min_distance:
        return [float('inf')]

    min_dist = min(min_distance)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Minimum_distance_to_people: {min_dist:.2f} m"
    )
    return [min_dist]


def maximum_distance_to_people(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians present
    if not _has_agents(agents):
        rclpy.logging.get_logger("hunav_evaluator").warn(
            "maximum_distance_to_people: no agents present, returning nan"
        )
        return [float('nan')]

    max_distance = list()
    for i in range(len(robot)):
        for agent in agents[i].agents:
            max_distance.append(
                euclidean_distance(robot[i].position, agent.position)
                - robot[i].radius
                - agent.radius
            )

    if not max_distance:
        return [float('nan')]

    max_dist = max(max_distance)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Maximum_distance_to_people: {max_dist:.2f} m"
    )
    return [max_dist]


def space_intrusions(
    agents: List[Agents], robot: List[Agent], k: SpaceType
) -> Tuple[float, List[int]]:
    # Guard: no pedestrians → 0% intrusion
    if not _has_agents(agents):
        return 0.0, [0] * len(robot)

    space_intrusions = 0
    space_intrusions_list = [0] * len(robot)

    for i in range(len(robot)):
        min_dist = np.inf
        for agent in agents[i].agents:
            d = agent_distance(robot[i], agent)
            min_dist = max(min(min_dist, d), 0.0)
        indicator = indicator_function_space(min_dist, k)
        if indicator:
            space_intrusions += 1
            space_intrusions_list[i] = 1

    space_intrusions = space_intrusions / len(space_intrusions_list)
    percentage = space_intrusions * 100.0

    return percentage, space_intrusions_list


def intimate_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> Tuple[float, List[int]]:
    percentage, slist = space_intrusions(agents, robot, SpaceType.INTIMATE)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Intimate_space_intrusions: {percentage:.2f} % of the total time"
    )
    return [percentage, slist]


def personal_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> Tuple[float, List[int]]:
    percentage, slist = space_intrusions(agents, robot, SpaceType.PERSONAL)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Personal_space_intrusions: {percentage:.2f} % of the total time"
    )
    return [percentage, slist]


def social_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> Tuple[float, List[int]]:
    percentage, slist = space_intrusions(agents, robot, SpaceType.SOCIAL)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Social_space_intrusions: {percentage:.2f} % of the total time"
    )
    return [percentage, slist]


def detect_groups(agents: List[Agents]) -> List[int]:
    group_ids = []
    if not agents or len(agents[0].agents) == 0:
        return group_ids
    for a in agents[0].agents:
        if a.group_id != -1 and ((a.group_id in group_ids) == False):
            group_ids.append(a.group_id)
    return group_ids


def group_space_intrusions(
    agents: List[Agents], robot: List[Agent], k: SpaceType
) -> Tuple[float, List[int]]:
    # Guard: no pedestrians → 0% intrusion
    if not _has_agents(agents):
        return [0.0]

    group_ids = detect_groups(agents)
    if len(group_ids) == 0:
        return [0.0]

    d = 1.5
    space_intrusions = 0
    group_list = [0] * len(robot)
    for i in range(len(robot)):
        min_dist = np.inf
        for id in group_ids:
            group_center = get_group_center(agents[i].agents, id, d)
            dist = (
                euclidean_distance(robot[i].position, group_center.position)
                - robot[i].radius
            )
            min_dist = max(min(min_dist, dist), 0.0)
        indicator = indicator_function_space(min_dist, k)
        if indicator:
            space_intrusions += 1
            group_list[i] = 1

    space_intrusions = space_intrusions / len(group_list)
    percentage = space_intrusions * 100.0

    return [percentage, group_list]


def group_intimate_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> List[float]:
    r = group_space_intrusions(agents, robot, SpaceType.INTIMATE)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Group_intimate_space_intrusions: {r[0]:.2f} % of the total time"
    )
    return r


def group_personal_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> List[float]:
    r = group_space_intrusions(agents, robot, SpaceType.PERSONAL)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Group_personal_space_intrusions: {r[0]:.2f} % of the total time"
    )
    return r


def group_social_space_intrusions(
    agents: List[Agents], robot: List[Agent]
) -> List[float]:
    r = group_space_intrusions(agents, robot, SpaceType.SOCIAL)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Group_social_space_intrusions: {r[0]:.2f} % of the total time"
    )
    return r


# SEAN 2.0
def collisions(agents: List[Agents], robot: List[Agent]) -> List[int]:
    robot_coll_list = [0] * len(robot)
    person_coll_list = [0] * len(robot)
    robot_collisions = 0
    person_collisions = 0

    # Guard: no pedestrians → no collisions
    if not _has_agents(agents):
        return robot_collisions, person_collisions, robot_coll_list, person_coll_list

    for i in range(len(robot)):
        for agent in agents[i].agents:
            if (
                euclidean_distance(robot[i].position, agent.position)
                - robot[i].radius
                - agent.radius
                < 0.02
            ):
                nrx = (
                    robot[i].position.position.x - agent.position.position.x
                ) * math.cos(agent.yaw) + (
                    robot[i].position.position.y - agent.position.position.y
                ) * math.sin(agent.yaw)
                nry = -(
                    robot[i].position.position.x - agent.position.position.x
                ) * math.sin(agent.yaw) + (
                    robot[i].position.position.y - agent.position.position.y
                ) * math.cos(agent.yaw)
                alpha = math.atan2(nry, nrx)

                nrx = (
                    agent.position.position.x - robot[i].position.position.x
                ) * math.cos(robot[i].yaw) + (
                    agent.position.position.y - robot[i].position.position.y
                ) * math.sin(robot[i].yaw)
                nry = -(
                    agent.position.position.x - robot[i].position.position.x
                ) * math.sin(robot[i].yaw) + (
                    agent.position.position.y - robot[i].position.position.y
                ) * math.cos(robot[i].yaw)
                alpha2 = math.atan2(nrx, nry)

                if abs(alpha) < abs(alpha2) and robot[i].linear_vel > agent.linear_vel:
                    robot_collisions += 1
                    robot_coll_list[i] = 1
                elif abs(alpha) > abs(alpha2) and robot[i].linear_vel < agent.linear_vel:
                    person_collisions += 1
                    person_coll_list[i] = 1
                elif abs(alpha) < abs(alpha2) and robot[i].linear_vel < agent.linear_vel:
                    robot_collisions += 1
                    robot_coll_list[i] = 1
                elif abs(alpha) > abs(alpha2) and robot[i].linear_vel > agent.linear_vel:
                    person_collisions += 1
                    person_coll_list[i] = 1
                elif abs(alpha) == abs(alpha2) and robot[i].linear_vel == agent.linear_vel:
                    robot_collisions += 1
                    person_collisions += 1
                    robot_coll_list[i] = 1
                    person_coll_list[i] = 1

    return robot_collisions, person_collisions, robot_coll_list, person_coll_list


def robot_on_person_collision(agents: List[Agents], robot: List[Agent]) -> List[int]:
    collision = collisions(agents, robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Robot_on_person_collision: {collision[0]} times"
    )
    return [collision[0], collision[2]]


def person_on_robot_collision(agents: List[Agents], robot: List[Agent]) -> List[int]:
    collision = collisions(agents, robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Person_on_robot_collision: {collision[1]} times"
    )
    return [collision[1], collision[3]]


def time_not_moving(agents: List[Agents], robot: List[Agent]) -> List[float]:
    not_moving = [0] * len(robot)
    time_step = total_time(agents, robot)[0] / len(agents)

    count = 0
    for index, r in enumerate(robot):
        if r.linear_vel < 0.01 and abs(r.angular_vel) < 0.02:  # fixed: was abs(r.angular_vel < 0.02)
            count = count + 1
            not_moving[index] = 1
    time_stopped = time_step * count
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Time_not_moving: {time_stopped:.2f} secs"
    )
    return [time_stopped, not_moving]


def goal_reached(agents: List[Agents], robot: List[Agent]) -> List[bool]:
    """Check whether the robot actually reached any of its goals.

    Uses the raw euclidean distance (without subtracting goal_radius) and a
    tight threshold so that near-misses or timeouts are not counted as
    successes.  The tolerance is the larger of ``goal_radius`` and a hard
    floor of 0.5 m to avoid the previous false-positive behaviour where
    ``goal_radius`` (often 1.0 m) was *subtracted* from the distance,
    effectively declaring success from 1.3 m away.
    """
    if not robot or not robot[-1].goals:
        return [False]

    goal_radius = robot[-1].goal_radius if robot[-1].goal_radius > 0 else 0.5
    tolerance = max(goal_radius, 0.5)

    for g in robot[-1].goals:
        dist = euclidean_distance(robot[-1].position, g)
        if dist <= tolerance:
            return [True]
    return [False]


def final_goal_distance(agents: List[Agents], robot: List[Agent]) -> List[float]:
    min_dist = np.inf
    if len(robot[-1].goals):
        for g in robot[-1].goals:
            dist = euclidean_distance(robot[-1].position, g)
            min_dist = max(min(min_dist, dist), 0.0)
    return [min_dist]


def minimum_goal_distance(agents: List[Agents], robot: List[Agent]) -> List[float]:
    min_dist = np.inf
    for r in robot:
        if len(r.goals):
            for g in r.goals:
                dist = euclidean_distance(r.position, g)
                min_dist = max(min(min_dist, dist), 0.0)
    return [min_dist]


# SocNavBench
def avg_robot_linear_speed(agents: List[Agents], robot: List[Agent]) -> List[float]:
    speed_list = []
    speed = 0
    for r in robot:
        speed_list.append(r.linear_vel)
        speed += r.linear_vel
    speed = speed / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_robot_speed: {speed:.2f} m/s"
    )
    return [speed, speed_list]


def avg_robot_angular_speed(agents: List[Agents], robot: List[Agent]) -> List[float]:
    speed_list = []
    speed = 0
    for r in robot:
        speed_list.append(r.angular_vel)
        speed += np.abs(r.angular_vel)
    speed = speed / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_robot_angular_speed: {speed:.2f} rad/s"
    )
    return [speed, speed_list]


def avg_acceleration(agents: List[Agents], robot: List[Agent]) -> List[float]:
    acceleration = 0
    acceleration_list = [0.0]
    for i in range(len(robot) - 1):
        dv = robot[i + 1].linear_vel - robot[i].linear_vel
        tf = rclpy.time.Time.from_msg(agents[i + 1].header.stamp)
        ti = rclpy.time.Time.from_msg(agents[i].header.stamp)
        dt = (tf - ti).nanoseconds / 1e9
        if dt != 0.0:
            accel = dv / dt
            acceleration += np.abs(accel)
            acceleration_list.append(accel)
        else:
            acceleration_list.append(0.0)
    acceleration = acceleration / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_robot_acceleration: {acceleration:.5f} m/s^2"
    )
    return [acceleration, acceleration_list]


def avg_overacceleration(agents: List[Agents], robot: List[Agent]) -> List[float]:
    jerk = 0
    jerk_list = [0.0]
    for i in range(len(robot) - 1):
        dv = robot[i + 1].linear_vel - robot[i].linear_vel
        tf = rclpy.time.Time.from_msg(agents[i + 1].header.stamp)
        ti = rclpy.time.Time.from_msg(agents[i].header.stamp)
        dur = (tf - ti).to_msg()
        dt = float(dur.sec + dur.nanosec / 1e9)
        if dt != 0.0:
            acceleration = dv / dt
            jerk += np.abs(acceleration / dt)
            jerk_list.append(acceleration / dt)
        else:
            jerk_list.append(0.0)
    jerk = jerk / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_robot_jerk(over_acceleration): {jerk:.5f} m/s^3"
    )
    return [jerk, jerk_list]


def avg_pedestrian_velocity(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians present
    if not _has_agents(agents):
        rclpy.logging.get_logger("hunav_evaluator").warn(
            "avg_pedestrian_velocity: no agents present, returning 0.0"
        )
        return [0.0, [0.0] * len(agents)]

    speed = 0
    speed_list = []
    total_agents = 0
    for i in range(len(agents)):
        speed2 = 0.0
        for agent in agents[i].agents:
            speed += agent.linear_vel
            speed2 += agent.linear_vel
            total_agents += 1
        if len(agents[i].agents) > 0:
            speed_list.append(speed2 / len(agents[i].agents))
        else:
            speed_list.append(0.0)

    speed = speed / total_agents if total_agents > 0 else 0.0  # fixed: was dividing by len(agents[0].agents) which crashes if 0
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_Pedestrian_speed: {speed:.2f} m/s"
    )
    return [speed, speed_list]


def avg_closest_pedestrian_velocity(agents, robot):
    # Guard: no pedestrians present
    if not _has_agents(agents):
        rclpy.logging.get_logger("hunav_evaluator").warn(
            "avg_closest_pedestrian_velocity: no agents present, returning 0.0"
        )
        return [0.0, [0.0] * len(robot)]

    speed = 0
    speed_list = []
    for i in range(len(robot)):
        min_dist = 10000
        closest = Agent()
        for agent in agents[i].agents:
            d = euclidean_distance(robot[i].position, agent.position)
            if d < min_dist:
                min_dist = d
                closest = agent
                if min_dist < 0.0:
                    min_dist = 0.0
        speed += closest.linear_vel
        speed_list.append(closest.linear_vel)
    if len(robot) > 0:
        speed = speed / len(robot)
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"Average_Closest_Pedestrian_speed: {speed:.2f} m/s"
    )
    return [speed, speed_list]


def avg_pedestrian_angle(agents, robot):
    pass


# metrics based on social force model
def social_force_on_agents(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians → force is 0
    if not _has_agents(agents):
        return [0.0, [0.0] * len(robot)]

    sfm = SFM()
    sf = 0.0
    sf_list = []
    for agts, rb in zip(agents, robot):
        f = sfm.modulusSocialForce2(rb, agts)
        sf += f
        sf_list.append(f)
    return [sf, sf_list]


def social_force_on_robot(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians → force is 0
    if not _has_agents(agents):
        return [0.0, [0.0] * len(robot)]

    sfm = SFM()
    sf = 0.0
    sf_list = []
    for agts, rb in zip(agents, robot):
        f = sfm.modulusSocialForce(rb, agts)
        sf += f
        sf_list.append(f)
    return [sf, sf_list]


def social_work(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians → work is 0
    if not _has_agents(agents):
        return [0.0, [0.0] * len(robot)]

    sfm = SFM()
    sw = 0.0
    sw_list = []
    for agts, rb in zip(agents, robot):
        f = sfm.computeSocialWork(rb, agts)
        sw += f
        sw_list.append(f)
    return [sw, sw_list]


def obstacle_force_on_agents(agents: List[Agents], robot: List[Agent]) -> List[float]:
    # Guard: no pedestrians → force is 0
    if not _has_agents(agents):
        return [0.0, [0.0] * len(agents)]

    sfm = SFM()
    of = 0.0
    of_list = []
    for agts in agents:
        if len(agts.agents) == 0:
            of_list.append(0.0)
            continue
        avg = 0.0
        for a in agts.agents:
            avg += np.linalg.norm(sfm.computeObstacleForce(a))
        avg = avg / len(agts.agents)
        of += avg
        of_list.append(avg)
    return [of, of_list]


def obstacle_force_on_robot(agents: List[Agents], robot: List[Agent]) -> List[float]:
    sfm = SFM()
    of = 0.0
    of_list = []
    for r in robot:
        f = np.linalg.norm(sfm.computeObstacleForce(r))
        of += f
        of_list.append(f)
    return [of, of_list]


# TODO
def path_irregularity(agents, robot):
    pass


# TODO
def path_efficiency(agents, robot):
    pass


# TODO
def static_obs_collision(agents, robot):
    pass


# ---- Custom threshold-based intrusion metrics ----

def intrusion_ratio_08m(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """Percentage of timesteps where the robot is closer than 0.8 m
    (edge-to-edge) to any pedestrian.

    Returns [ratio_percent, per_step_indicator_list].
    """
    if not _has_agents(agents):
        return [0.0, [0] * len(robot)]

    threshold = 0.8
    intrusion_count = 0
    step_list = [0] * len(robot)

    for i in range(len(robot)):
        min_dist = np.inf
        for agent in agents[i].agents:
            d = agent_distance(robot[i], agent)
            min_dist = max(min(min_dist, d), 0.0)
        if min_dist < threshold:
            intrusion_count += 1
            step_list[i] = 1

    ratio = (intrusion_count / len(step_list)) * 100.0 if step_list else 0.0
    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"intrusion_ratio_08m: {ratio:.2f}% of timesteps within {threshold} m"
    )
    return [ratio, step_list]


def intrusion_time_08m(agents: List[Agents], robot: List[Agent]) -> List[float]:
    """Total time (seconds) the robot spends closer than 0.8 m (edge-to-edge)
    to any pedestrian.

    Returns [total_seconds, per_step_indicator_list].
    """
    if not _has_agents(agents):
        return [0.0, [0] * len(robot)]

    threshold = 0.8
    step_list = [0] * len(robot)
    for i in range(len(robot)):
        min_dist = np.inf
        for agent in agents[i].agents:
            d = agent_distance(robot[i], agent)
            min_dist = max(min(min_dist, d), 0.0)
        if min_dist < threshold:
            step_list[i] = 1

    # Convert step count to seconds using the total duration
    total_secs = total_time(agents, robot)[0]
    n_steps = len(robot)
    intrusion_steps = sum(step_list)
    intrusion_seconds = (intrusion_steps / n_steps) * total_secs if n_steps > 0 else 0.0

    rclpy.logging.get_logger("hunav_evaluator").debug(
        f"intrusion_time_08m: {intrusion_seconds:.2f} s within {threshold} m"
    )
    return [intrusion_seconds, step_list]


metrics = {
    "time_to_reach_goal": total_time,
    "path_length": robot_path_length,
    "cumulative_heading_changes": cumulative_heading_changes,
    "avg_distance_to_closest_person": avg_closest_person,
    "minimum_distance_to_people": minimum_distance_to_people,
    "maximum_distance_to_people": maximum_distance_to_people,
    "intimate_space_intrusions": intimate_space_intrusions,
    "personal_space_intrusions": personal_space_intrusions,
    "social_space_intrusions": social_space_intrusions,
    "group_intimate_space_intrusions": group_intimate_space_intrusions,
    "group_personal_space_intrusions": group_personal_space_intrusions,
    "group_social_space_intrusions": group_social_space_intrusions,
    "completed": goal_reached,
    "minimum_distance_to_target": minimum_goal_distance,
    "final_distance_to_target": final_goal_distance,
    "robot_on_person_collision": robot_on_person_collision,
    "person_on_robot_collision": person_on_robot_collision,
    "time_not_moving": time_not_moving,
    "avg_robot_linear_speed": avg_robot_linear_speed,
    "avg_robot_angular_speed": avg_robot_angular_speed,
    "avg_acceleration": avg_acceleration,
    "avg_overacceleration": avg_overacceleration,
    "avg_pedestrian_velocity": avg_pedestrian_velocity,
    "avg_closest_pedestrian_velocity": avg_closest_pedestrian_velocity,
    "social_force_on_agents": social_force_on_agents,
    "social_force_on_robot": social_force_on_robot,
    "social_work": social_work,
    "obstacle_force_on_robot": obstacle_force_on_robot,
    "obstacle_force_on_agents": obstacle_force_on_agents,
    "intrusion_ratio_08m": intrusion_ratio_08m,
    "intrusion_time_08m": intrusion_time_08m,
}