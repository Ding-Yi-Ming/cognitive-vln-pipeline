"""Consume RTAB-Map's optimized, fused ground/obstacle clouds in ROS 2.

RTAB-Map owns registration, sensor synchronization, pose-graph optimization
and loop closure. This adapter replaces its previous snapshot on every update,
rather than accumulating pre-loop-closure coordinates. No GPT or NavMesh.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..io import write_json


def traversability_grid(ground, obstacles, foot_z, *, cell=.1, radius=.30,
                        height=.8, max_step=.18):
    """ROS map frame (x/y horizontal, z up). Return ROS occupancy row order.

    Ground-classified points are positive support. Observed lower surfaces and
    body-height obstacles are blocked. Unobserved space is -1, not free.
    The radius includes the chosen physical robot safety margin.
    """
    if not (0<cell<=1 and radius>=0 and height>max_step>0 and np.isfinite(foot_z)):
        raise ValueError("invalid robot geometry or floor height")
    ground=np.asarray(ground,dtype=float).reshape(-1,3)
    obstacles=np.asarray(obstacles,dtype=float).reshape(-1,3)
    ground=ground[np.isfinite(ground).all(axis=1)]
    obstacles=obstacles[np.isfinite(obstacles).all(axis=1)]
    support=ground[np.abs(ground[:,2]-foot_z)<=.105]
    low=ground[ground[:,2]<foot_z-max_step]
    walls=obstacles[(obstacles[:,2]-foot_z>=-.105)&(obstacles[:,2]-foot_z<=height)]
    arrays=[np.floor(p[:,:2]/cell).astype(np.int64) for p in (support,low,walls)]
    points=np.concatenate(arrays)
    if not len(points):
        raise ValueError("waiting for measured ground or obstacle support")
    origin=points.min(axis=0)-2
    shape=tuple(points.max(axis=0)-origin+3)
    if np.prod(shape,dtype=np.float64)>8_000_000:
        raise ValueError("SLAM map exceeds bounded single-layer raster; check units and TF")
    masks=[]
    for p in arrays:
        mask=np.zeros(shape,dtype=bool)
        if len(p): mask[tuple((p-origin).T)]=True
        masks.append(mask)
    support,lower,wall=masks
    blocked=wall|(lower&~support)
    free=support&~blocked
    clearance=np.maximum(0.,distance_transform_edt(free)*cell-cell*.5)
    nav=free&(clearance+1e-8>=radius)
    # Confirmed narrow or unsafe areas are lethal; unknown remains unknown.
    result=np.full(shape,-1,dtype=np.int8)
    result[blocked|free]=100
    result[nav]=0
    return {"resolution_m":float(cell),"origin_xy_m":(origin*cell).tolist(),
            "width":int(shape[0]),"height":int(shape[1]),
            "data":result.T.ravel().astype(int).tolist()}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ground-topic",default="/rtabmap/cloud_ground")
    p.add_argument("--obstacle-topic",default="/rtabmap/cloud_obstacles")
    p.add_argument("--map-frame",default="map")
    p.add_argument("--base-frame",default="base_footprint",
                   help="Calibrated TF frame at the robot's ground-contact height")
    p.add_argument("--map-topic",default="/cognitive_vln/traversability")
    p.add_argument("--cell",type=float,default=.10)
    p.add_argument("--radius",type=float,required=True,help="Measured robot radius plus safety margin (m)")
    p.add_argument("--height",type=float,required=True,help="Measured collision height (m)")
    p.add_argument("--output",required=True,help="Latest optimized occupancy snapshot JSON")
    args=p.parse_args(argv)
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.time import Time
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from nav_msgs.msg import OccupancyGrid
        from sensor_msgs.msg import PointCloud2
        from sensor_msgs_py import point_cloud2
        from tf2_ros import Buffer, TransformListener, TransformException
        from message_filters import Subscriber, TimeSynchronizer
    except ImportError as exc:
        raise SystemExit("Run inside the ROS 2 environment with rclpy, tf2_ros, message_filters, nav_msgs and sensor_msgs_py installed.") from exc

    class Bridge(Node):
        def __init__(self):
            super().__init__("cognitive_traversability")
            self.tf=Buffer()
            self.listener=TransformListener(self.tf,self)
            # Upstream assembled ground and obstacle clouds share an optimized map stamp.
            self.ground=Subscriber(self,PointCloud2,args.ground_topic)
            self.obstacles=Subscriber(self,PointCloud2,args.obstacle_topic)
            self.sync=TimeSynchronizer([self.ground,self.obstacles],10)
            self.sync.registerCallback(self.update)
            qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)
            self.pub=self.create_publisher(OccupancyGrid,args.map_topic,qos)
            self.get_logger().info("Waiting for synchronized RTAB-Map clouds and calibrated map/base TF")

        @staticmethod
        def xyz(msg):
            values=point_cloud2.read_points(msg,field_names=("x","y","z"),skip_nans=True)
            # Humble may return a structured numpy array; older versions return an iterator.
            if isinstance(values,np.ndarray) and values.dtype.names:
                return np.column_stack([values[name] for name in ("x","y","z")])
            return np.asarray(list(values),dtype=float).reshape(-1,3)

        def update(self,ground,obstacles):
            if ground.header.frame_id!=args.map_frame or obstacles.header.frame_id!=args.map_frame:
                self.get_logger().error("Expected both optimized clouds in "+args.map_frame+"; refusing unregistered coordinates")
                return
            try:
                tf=self.tf.lookup_transform(args.map_frame,args.base_frame,Time.from_msg(ground.header.stamp))
                foot=tf.transform.translation.z
                snapshot=traversability_grid(self.xyz(ground),self.xyz(obstacles),foot,
                            cell=args.cell,radius=args.radius,height=args.height)
            except (TransformException,ValueError) as error:
                self.get_logger().warn(str(error))
                return
            msg=OccupancyGrid()
            msg.header=ground.header
            msg.info.resolution=snapshot["resolution_m"]
            msg.info.width=snapshot["width"];msg.info.height=snapshot["height"]
            msg.info.origin.position.x,msg.info.origin.position.y=snapshot["origin_xy_m"]
            msg.info.origin.position.z=float(foot)
            msg.info.origin.orientation.w=1.
            msg.data=snapshot["data"]
            self.pub.publish(msg)
            write_json(Path(args.output),{**snapshot,"source":"rtabmap_optimized_rgbd_lidar",
                       "map_frame":args.map_frame,"floor_z_m":float(foot),
                       "robot_radius_m":args.radius,"robot_height_m":args.height,
                       "stamp":{"sec":ground.header.stamp.sec,"nanosec":ground.header.stamp.nanosec}})

    rclpy.init()
    node=Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__=="__main__":
    main()
