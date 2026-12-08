import heapq
import random
import numpy as np


def manhattan_distance(start, goal):
    return abs(start[0] - goal[0]) + abs(start[1] - goal[1])


BOARD_SIZE = (14, 17)  # (rows, cols) of the board matrix


class MapObject:
    def __init__(self, detail_type, rotation=(0, 0, 0)):
        self.detail_type = detail_type
        self.rotation = rotation

    def __repr__(self):
        return str(self.detail_type)


class Map:
    def __init__(self, shape=BOARD_SIZE):
        self.plane_shape = shape
        self.plane = np.full(shape, MapObject("o"), dtype=MapObject)
        self.occupied_points = []

    def _in_bounds(self, row, col):
        return 0 <= row < self.plane_shape[0] and 0 <= col < self.plane_shape[1]

    def generate_start(self):
        point = None
        while point is None or point in self.occupied_points:
            start_row = random.randint(0, self.plane_shape[0] - 1)
            start_col = random.randint(0, self.plane_shape[1] - 1)
            point = (start_row, start_col)
        return point

    def generate_end(self, start_point, path_length):
        row, col = start_point
        possible_positions = []

        for _ in range(100):
            new_row = random.randint(
                max(0, row - path_length),
                min(self.plane_shape[0] - 1, row + path_length),
            )
            new_col = random.randint(
                max(0, col - path_length),
                min(self.plane_shape[1] - 1, col + path_length),
            )
            if abs(new_row - row) + abs(new_col - col) == path_length:
                possible_positions.append((new_row, new_col))

        possible_positions = [
            point for point in possible_positions if point not in self.occupied_points
        ]
        return random.choice(possible_positions) if possible_positions else start_point

    def astar(self, start, goal):
        open_list = []
        heapq.heappush(open_list, (0, start))

        g_costs = {start: 0}

        came_from = {start: None}

        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]

        while open_list:
            _, current_pos = heapq.heappop(open_list)

            if current_pos == goal:
                path = []
                while current_pos is not None:
                    path.append(current_pos)
                    current_pos = came_from[current_pos]
                return path[::-1]

            for direction in directions:
                neighbor = (
                    current_pos[0] + direction[0],
                    current_pos[1] + direction[1],
                )
                if self._in_bounds(*neighbor) and self.plane[neighbor].detail_type in ["F", "o"]:
                    tentative_g_cost = g_costs[current_pos] + 1

                    if neighbor not in g_costs or tentative_g_cost < g_costs[neighbor]:
                        g_costs[neighbor] = tentative_g_cost
                        priority = tentative_g_cost + manhattan_distance(neighbor, goal)
                        heapq.heappush(open_list, (priority, neighbor))
                        came_from[neighbor] = current_pos
        return None

    def write_path(self, route):
        self.occupied_points.extend(route)

    # (previous direction, next direction) -> (piece, rotation about y)
    TURNS = {
        ((1, 0), (0, -1)): ("L", np.pi),
        ((0, 1), (1, 0)): ("L", np.pi / 2),
        ((-1, 0), (0, 1)): ("L", 0),
        ((0, -1), (-1, 0)): ("L", -np.pi / 2),
        ((0, 1), (-1, 0)): ("R", -np.pi / 2),
        ((1, 0), (0, 1)): ("R", 0),
        ((0, -1), (1, 0)): ("R", np.pi / 2),
        ((-1, 0), (0, -1)): ("R", np.pi),
    }
    # direction of a straight piece -> rotation about y (north-south is 0)
    STRAIGHTS = {(1, 0): -np.pi / 2, (-1, 0): np.pi / 2, (0, 1): np.pi}

    def define_turn(self, previous_direction, future_direction):
        turn = self.TURNS.get((previous_direction, future_direction))
        if turn is None:
            print("!!!!!!!! TRIED DEFINE TURN BUT UNSUCCESSFULLY")
            return MapObject("o")
        return MapObject(turn[0], (0, turn[1], 0))

    def define_border(self, direction, detail_type):
        border_rotations = [0, -np.pi / 2, np.pi, np.pi / 2]
        turns = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        if direction in turns:
            rotation = border_rotations[turns.index(direction)]
            return MapObject(detail_type, (0, rotation, 0))
        return None

    def check_crossroad(self, point):
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        for direction in directions:
            neighbour = (point[0] + direction[0], point[1] + direction[1])
            if (
                not self._in_bounds(*neighbour)
                or self.plane[neighbour].detail_type == "o"
            ):
                return False

        return True

    def postprocess_route(self, route):
        for i in range(1, len(route) - 1):  # from 2nd to 1 before last
            previous_direction = (
                route[i][1] - route[i - 1][1],
                route[i][0] - route[i - 1][0],
            )
            future_direction = (
                route[i + 1][1] - route[i][1],
                route[i + 1][0] - route[i][0],
            )
            if previous_direction != future_direction:
                turn_type = self.define_turn(previous_direction, future_direction)
                self.plane[route[i]] = turn_type
            elif previous_direction in self.STRAIGHTS:
                self.plane[route[i]] = MapObject(
                    "F", (0, self.STRAIGHTS[previous_direction], 0)
                )
            else:
                self.plane[route[i]] = MapObject("F")

        start_future_direction = (route[1][1] - route[0][1], route[1][0] - route[0][0])
        self.plane[route[0]] = self.define_border(start_future_direction, "S")
        end_previous_direction = (
            route[-1][1] - route[-2][1],
            route[-1][0] - route[-2][0],
        )
        self.plane[route[-1]] = self.define_border(end_previous_direction, "E")

        for i in range(1, len(route) - 1):
            if self.plane[route[i]].detail_type != "o" and self.check_crossroad(
                route[i]
            ):
                self.plane[route[i]] = MapObject("C")

    def create_plane(self, num, path_length_range=(10, 20)):
        for _ in range(num):
            route = None
            for _attempt in range(100):  # start or end may be walled in by earlier paths
                start_point, end_point = None, None
                while start_point == end_point:
                    path_length = random.randint(path_length_range[0], path_length_range[1])
                    start_point = self.generate_start()
                    end_point = self.generate_end(start_point, path_length)
                route = self.astar(start_point, end_point)
                if route is not None:
                    break
            if route is None:
                continue
            self.write_path(route)
            self.postprocess_route(route)

        return self.plane
