import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import os
from pathlib import Path
from loguru import logger

from utils import latlon_to_pixels, delta_latlon_to_meters


class DronePosition:
    # Constants
    MIN_MATCH_COUNT = 10
    RANSAC_THRESHOLD = 5.0
    LIGHTGLUE_THRESHOLD = 0.2
    MIN_PNP_INLIERS = 4
    
    def __init__(self):

        # General
        self.drone_path = 'drone.png'
        self.sat_path = 'sat_40.70178897_-73.99330167.png'
        self.results_dir = Path(__file__).parent / 'my_results'
        
        # Create results directory if it doesn't exist
        self.results_dir.mkdir(exist_ok=True)

        # Satellite info
        self.mpp = 0.905  # Meter per pixel of the satellite image
        self.sat_top_left = np.array([40.70178897, -73.99330167])  # (Latitude, Longitude) of the top left pixel

        # Drone's camera
        fx = fy = 920.  # 890
        cx = 645.
        cy = 323.
        self.camera_mat = np.array([[fx, 0, cx],
                                    [0, fy, cy],
                                    [0, 0, 1]])

        # World waypoints
        self.waypoints = np.array([[40.69961509703899, -73.98978172432932],
                                   [40.699821453971865, -73.98976595014747],
                                   [40.70006040530168, -73.98974433372055],
                                   [40.70022484365462, -73.98973431293507]])

    def find_matches(self):
        """
        Find Matches between drone's frame and satellite image
        """
        # Load images
        drone_img = cv2.imread(self.drone_path)
        sat_img = cv2.imread(self.sat_path)
        
        if drone_img is None or sat_img is None:
            raise ValueError("Could not load images. Check file paths.")
        
        # Convert to RGB for LightGlue (it expects RGB)
        drone_rgb = cv2.cvtColor(drone_img, cv2.COLOR_BGR2RGB)
        sat_rgb = cv2.cvtColor(sat_img, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Images for the processor
        drone_pil = Image.fromarray(drone_rgb)
        sat_pil = Image.fromarray(sat_rgb)
        images = [drone_pil, sat_pil]
        
        # Load LightGlue model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        processor = AutoImageProcessor.from_pretrained("ETH-CVG/lightglue_superpoint")
        model = AutoModel.from_pretrained("ETH-CVG/lightglue_superpoint").to(device)
        
        # Prepare inputs
        inputs = processor(images, return_tensors="pt")
        if device.type == 'cuda':
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Post-process to get clean keypoints and matches
        image_sizes = [[(img.height, img.width) for img in images]]
        processed_outputs = processor.post_process_keypoint_matching(
            outputs, image_sizes, threshold=self.LIGHTGLUE_THRESHOLD
        )
        
        # Extract matched keypoints
        output = processed_outputs[0]
        mkpts_drone = output["keypoints0"].numpy()
        mkpts_sat = output["keypoints1"].numpy()
        matching_scores = output["matching_scores"].numpy()
        
        # Store for later use
        self.mkpts_drone = mkpts_drone
        self.mkpts_sat = mkpts_sat
        self.matching_scores = matching_scores
        
        logger.info(f"Found {len(mkpts_drone)} matches between drone and satellite images")
        
        # Plot matches
        self._plot_matches(drone_rgb, sat_rgb, mkpts_drone, mkpts_sat, matching_scores)
        
    def _plot_matches(self, drone_rgb, sat_rgb, mkpts_drone, mkpts_sat, scores):
        """Helper function to plot matches"""
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        # Handle different image heights by padding with zeros
        h1, w1 = drone_rgb.shape[:2]
        h2, w2 = sat_rgb.shape[:2]
        max_h = max(h1, h2)
        
        # Pad images to same height
        if h1 < max_h:
            pad_h = max_h - h1
            drone_rgb = np.pad(drone_rgb, ((0, pad_h), (0, 0), (0, 0)), mode='constant')
        if h2 < max_h:
            pad_h = max_h - h2
            sat_rgb = np.pad(sat_rgb, ((0, pad_h), (0, 0), (0, 0)), mode='constant')
        
        # Create side-by-side image
        combined = np.hstack((drone_rgb, sat_rgb))
        ax.imshow(combined)
        
        # Plot matches with color coding based on confidence
        for i in range(len(mkpts_drone)):
            x1, y1 = mkpts_drone[i]
            x2, y2 = mkpts_sat[i]
            x2 += drone_rgb.shape[1]  # Offset for hstack
            
            # Color based on matching score (higher score = more green)
            confidence = scores[i]
            color = plt.cm.RdYlGn(confidence)  # Red to Yellow to Green colormap
            
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=1, alpha=0.7)
            ax.scatter([x1, x2], [y1, y2], c=[color], s=3)
        
        ax.set_title(f'Feature Matches: {len(mkpts_drone)} correspondences')
        ax.axis('off')
        plt.tight_layout()
        
        # Save to results directory
        matches_path = self.results_dir / 'matches.png'
        plt.savefig(matches_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.success(f"Matches plotted and saved to '{matches_path}'")

    def find_footprint(self):
        """
        Find Footprint of drone's frame in the satellite image
        """
        if not hasattr(self, 'mkpts_drone') or self.mkpts_drone is None:
            raise ValueError("Run find_matches() first to get keypoints.")
        
        if len(self.mkpts_drone) < self.MIN_MATCH_COUNT:
            logger.warning(f"Not enough matches found - {len(self.mkpts_drone)}/{self.MIN_MATCH_COUNT}. Footprint may be unreliable.")
            # Could return or raise, but proceed for demo
        
        # Compute homography: map from drone (src) to sat (dst)
        self.homography, self.mask = cv2.findHomography(
            self.mkpts_drone, 
            self.mkpts_sat, 
            cv2.RANSAC, # Handle outliers, choose the best H(homography transformation matrix)
            self.RANSAC_THRESHOLD  # Reprojection threshold in pixels
        )
        
        # Check inliers
        inliers_count = np.sum(self.mask)
        logger.info(f"Homography computed with {inliers_count} inliers out of {len(self.mkpts_drone)} matches.")
        
        if self.homography is None or inliers_count < 4:
            raise ValueError("Homography computation failed - too few inliers.")
        
        # Get drone image dimensions for corners
        drone_img = cv2.imread(self.drone_path)
        h, w = drone_img.shape[:2]
        
        # Drone corners (top-left, top-right, bottom-right, bottom-left)
        pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
        
        # Project corners to satellite using homography
        dst = cv2.perspectiveTransform(pts, self.homography)
        
        # Load satellite image and draw the footprint
        sat_img = cv2.imread(self.sat_path)
        # Draw green polygon (closed=True), thickness=3, anti-aliased
        cv2.polylines(sat_img, [np.int32(dst)], True, (0, 255, 0), 3, cv2.LINE_AA)
        
        # Save to results directory
        footprint_path = self.results_dir / 'footprint.png'
        cv2.imwrite(str(footprint_path), sat_img)
        logger.success(f"Footprint plotted and saved to '{footprint_path}'")

    def estimate_drone_position(self):
        """
        Estimates drone's position and orientation using PNP algorithm
        """
        if not hasattr(self, 'mkpts_drone') or self.mkpts_drone is None:
            raise ValueError("Run find_matches() first to get keypoints.")
        
        # Optional: Filter points using homography inliers (if find_footprint ran)
        if hasattr(self, 'mask') and self.mask is not None:
            inlier_indices = np.where(self.mask.flatten() == 1)[0]
            mkpts_drone_filtered = self.mkpts_drone[inlier_indices]
            mkpts_sat_filtered = self.mkpts_sat[inlier_indices]
            logger.info(f"Using {len(mkpts_drone_filtered)} homography inliers for PnP (out of {len(self.mkpts_drone)} total matches).")
        else:
            mkpts_drone_filtered = self.mkpts_drone
            mkpts_sat_filtered = self.mkpts_sat
            logger.info("No homography mask available; using all matches for PnP.")
        
        # Step 1: Convert satellite 2D pixels to 3D world points in meters (Z=0)
        points_3d = np.hstack((mkpts_sat_filtered * self.mpp, np.zeros((len(mkpts_sat_filtered), 1))))
        
        # Step 2: Drone 2D image points
        points_2d = mkpts_drone_filtered
        
        # Fix: Cast to float32 for OpenCV compatibility
        points_3d = points_3d.astype(np.float32)
        points_2d = points_2d.astype(np.float32)
        
        # Step 3: Solve PnP with RANSAC (no distortion)
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3d,
            points_2d,
            self.camera_mat,
            None  # Assume no lens distortion
        )
        
        if not success or (inliers is None) or (len(inliers) < self.MIN_PNP_INLIERS):
            raise ValueError(f"PnP failed or too few inliers ({len(inliers if inliers is not None else 0)}). Try lowering LightGlue threshold or checking camera matrix.")
        
        # Store raw outputs
        self.rvec = rvec
        self.tvec = tvec
        
        # Step 4: Convert tvec to world frame
        R, _ = cv2.Rodrigues(rvec)
        self.tvec_w = -np.dot(R.T, tvec)
        
        logger.info(f"Drone position in world frame (meters): X={self.tvec_w[0][0]:.2f}, Y={self.tvec_w[1][0]:.2f}, Z={self.tvec_w[2][0]:.2f} (height)")
        logger.info(f"PnP used {len(inliers)} inliers out of {len(points_3d)} points.")
        
        # Step 5: Draw drone position on satellite
        x_px = self.tvec_w[0][0] / self.mpp
        y_px = self.tvec_w[1][0] / self.mpp
        drone_pos_px = (int(round(x_px)), int(round(y_px)))
        
        sat_img = cv2.imread(self.sat_path)
        cv2.circle(sat_img, drone_pos_px, 5, (0, 255, 0), -1) 
        
        pos_path = self.results_dir / 'drone_pos.png'
        cv2.imwrite(str(pos_path), sat_img)
        logger.success(f"Drone position plotted and saved to '{pos_path}'")

    def project_waypoints(self):
        """
        Project waypoints (lat, lon) to drone's body frame using extrinsic matrix (R|T)
        """
        if self.rvec is None or self.tvec is None:
            raise ValueError("Run estimate_drone_position first")
        
        # Convert to world meters (Z=0)
        waypoints_m = np.array([delta_latlon_to_meters(self.sat_top_left[0], self.sat_top_left[1], wp[0], wp[1]) for wp in self.waypoints])
        waypoints_3d = np.hstack((waypoints_m, np.zeros((len(waypoints_m), 1))))
        waypoints_3d[:,1] = -waypoints_3d[:,1]  # Flip Y for positive north
        # Build extrinsics
        R, _ = cv2.Rodrigues(self.rvec)
        
        # Project to body: P_body = R @ P_world + tvec (batch column mult)
        self.waypoints_body = (R @ waypoints_3d.T).T + self.tvec.flatten()
        
        logger.info("Waypoints in drone body frame (meters):\n" + str(self.waypoints_body))
        
    def draw_waypoints_extrinsic(self):
        """
        Draws waypoints on drone's image using extrinsic matrix (via body-frame projection)
        """
        if not hasattr(self, 'waypoints_body') or self.waypoints_body is None:
            raise ValueError("Run project_waypoints() first to get body-frame waypoints.")
        
        # Project 3D body to 2D image (identity extrinsics)
        rvec_zero = np.zeros(3, dtype=np.float32)
        tvec_zero = np.zeros(3, dtype=np.float32)
        points_2d, _ = cv2.projectPoints(
            self.waypoints_body,
            rvec_zero,
            tvec_zero,
            self.camera_mat,
            None
        )
        points_2d = points_2d.reshape(-1, 2).astype(int)
        
        # Draw on drone image with bounds checking
        drone_img = cv2.imread(self.drone_path)
        h, w = drone_img.shape[:2]
        for pt in points_2d:
            u, v = pt
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(drone_img, (u, v), 5, (0, 255, 0), -1)  # Green circles
            else:
                logger.warning(f"Skipping off-bound point: {pt}")
        
        proj_path = self.results_dir / 'waypoints_proj.png'
        cv2.imwrite(str(proj_path), drone_img)
        logger.success(f"Waypoints projected and saved to '{proj_path}'")
        logger.info("Projected 2D points (u,v):\n" + str(points_2d))

    def draw_waypoints_homography(self):
        """
        Draws waypoints (lat, lon) on drone's image using homography
        """
        if not hasattr(self, 'homography') or self.homography is None:
            raise ValueError("Run find_footprint() first to get homography.")
        
        # Convert to satellite pixels
        waypoints_px = latlon_to_pixels(self.waypoints, self.mpp, self.sat_top_left)
        
        # Switch columns: [i, j] → [j, i] = [col, row] = [x, y]
        waypoints_px = waypoints_px[:, [1, 0]]
        
        # Inverse homography
        hom_inv = np.linalg.inv(self.homography)
        
        # Project homogeneous
        waypoints_hom = np.hstack((waypoints_px, np.ones((len(waypoints_px), 1))))
        waypoints_drone_hom = waypoints_hom @ hom_inv.T
        points_2d = (waypoints_drone_hom[:, :2] / waypoints_drone_hom[:, 2:]).astype(int)
        
        # Draw with bounds check
        drone_img = cv2.imread(self.drone_path)
        h, w = drone_img.shape[:2]
        for pt in points_2d:
            u, v = pt
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(drone_img, (u, v), 5, (0, 0, 255), -1)  # Red circles
            else:
                logger.warning(f"Skipping off-bound point: {pt}")
        
        hom_path = self.results_dir / 'waypoints_hom.png'
        cv2.imwrite(str(hom_path), drone_img)
        logger.success(f"Waypoints homography saved to '{hom_path}'")

if __name__ == '__main__':
    drone_pos = DronePosition()

    # Estimate drone's position
    drone_pos.find_matches()
    drone_pos.find_footprint()
    drone_pos.estimate_drone_position()

    # Convert the waypoints
    drone_pos.project_waypoints()
    drone_pos.draw_waypoints_extrinsic()
    drone_pos.draw_waypoints_homography()
