import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, Image
import sensor_msgs_py.point_cloud2 as pc2
import open3d as o3d
import numpy as np
import cv2
import os
import argparse
import sys
from cv_bridge import CvBridge

class LidarCameraAccumulator(Node):
    def __init__(self, output_dir):
        super().__init__('lidar_camera_accumulator')

        # 출력 디렉토리 설정
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            self.get_logger().info(f'폴더 생성 완료: {self.output_dir}')

        # 1. 라이다 토픽 구독 (Livox)
        self.lidar_subscription = self.create_subscription(
            PointCloud2,
            '/livox/lidar',
            self.lidar_callback,
            10)

        # 2. 카메라 토픽 구독
        self.camera_subscription = self.create_subscription(
            Image,
            '/camera/camera/color/image_raw',
            self.camera_callback,
            10)

        self.bridge = CvBridge()
        self.latest_image = None
        self.accumulated_points = []
        self.frame_count = 0

        # 10초 누적 설정 (Livox 10Hz 기준 100프레임)
        self.max_frames = 100
        self.is_saved = False

        self.get_logger().info(f'--- 데이터 수집 시작 (약 10초, {self.max_frames} 프레임) ---')
        self.get_logger().info(f'저장 경로: {os.path.abspath(self.output_dir)}')

    def camera_callback(self, msg):
        if self.is_saved:
            return
        self.latest_image = msg

    def lidar_callback(self, msg):
        if self.is_saved:
            return

        # x, y, z와 intensity 필드 읽기
        points = pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True)
        self.accumulated_points.extend(list(points))
        self.frame_count += 1

        if self.frame_count % 10 == 0:
            self.get_logger().info(f'진행률: {self.frame_count}/{self.max_frames} 프레임 수집됨...')

        if self.frame_count >= self.max_frames:
            self.save_data()

    def save_data(self):
        self.is_saved = True
        self.get_logger().info('데이터 저장 프로세스 시작...')

        # [A] 카메라 이미지 저장
        if self.latest_image is not None:
            try:
                cv_image = self.bridge.imgmsg_to_cv2(self.latest_image, desired_encoding='bgr8')
                img_path = os.path.join(self.output_dir, "calibration_image.png")
                cv2.imwrite(img_path, cv_image)
                self.get_logger().info(f'✅ 이미지 저장 완료: {img_path}')
            except Exception as e:
                self.get_logger().error(f'❌ 이미지 저장 실패: {str(e)}')
        else:
            self.get_logger().warning('⚠️ 저장할 이미지가 없습니다.')

        # [B] 라이다 PCD 저장 (Intensity 반영)
        try:
            self.get_logger().info('PCD 변환 및 Intensity 계산 중...')
            raw_data = np.array(self.accumulated_points)

            # 1. XYZ 좌표 추출
            xyz = np.zeros((len(raw_data), 3))
            xyz[:, 0] = raw_data['x']
            xyz[:, 1] = raw_data['y']
            xyz[:, 2] = raw_data['z']

            # 2. Intensity 추출 및 0~1 정규화
            intensity = raw_data['intensity'].astype(np.float64)
            i_min, i_max = np.min(intensity), np.max(intensity)

            if i_max > i_min:
                intensity_norm = (intensity - i_min) / (i_max - i_min)
            else:
                intensity_norm = np.zeros_like(intensity)

            # 3. Open3D 컬러 필드에 매핑 (흑백 시각화)
            colors = np.stack([intensity_norm, intensity_norm, intensity_norm], axis=-1)

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz)

            # VectorColorVector 대신 Vector3dVector 사용 (호환성 해결)
            pcd.colors = o3d.utility.Vector3dVector(colors)

            pcd_path = os.path.join(self.output_dir, "accumulated_cloud.pcd")
            o3d.io.write_point_cloud(pcd_path, pcd)

            self.get_logger().info('-----------------------------------------')
            self.get_logger().info(f'✅ PCD 저장 완료: {pcd_path}')
            self.get_logger().info(f'✅ 총 포인트 수: {len(xyz)}')
            self.get_logger().info('-----------------------------------------')

        except Exception as e:
            self.get_logger().error(f'❌ PCD 저장 실패: {str(e)}')

        # 프로세스 강제 종료
        self.get_logger().info('모든 작업이 완료되었습니다. 프로그램을 종료합니다.')
        rclpy.shutdown()
        sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description='LiDAR and Camera data accumulator')
    parser.add_argument('--output_dir', type=str, default='./data', help='데이터를 저장할 디렉토리 경로')

    args, unknown = parser.parse_known_args()

    rclpy.init(args=unknown)
    node = LidarCameraAccumulator(output_dir=args.output_dir)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
