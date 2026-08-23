import os
import random
import numpy as np
import torch
import json
import pickle

from torch.utils.data import Dataset
import torchvision.transforms.functional as F
import pickle
from torch.utils.data import Dataset
import webdataset as wds
# from lib.utils.train_util import print
from PIL import Image
import cv2
import av

from omegaconf import OmegaConf, ListConfig

def load_pose(path):
    with open(path, 'rb') as f:
        pose_param = json.load(f)
    c2w = np.array(pose_param['cam_param'], dtype=np.float32).reshape(4,4)
    cam_center = c2w[:3, 3]
    w2c = np.linalg.inv(c2w)
    # pose[:,:2] *= -1
    # pose = np.loadtxt(path, dtype=np.float32, delimiter=' ').reshape(9, 4)
    return [torch.from_numpy(w2c), torch.from_numpy(cam_center)]

def load_npy(file_path):
    return np.load(file_path, allow_pickle=True)

def load_smpl(path, smpl_type='smpl'):
    filetype = path.split('.')[-1]
    with open(path, 'rb') as f:
        if filetype=='pkl':
            smpl_param_data = pickle.load(f)
        elif filetype == 'json':
            smpl_param_data = json.load(f)
        else:
            assert False

    if smpl_type=='smpl':
        with open(os.path.join(os.path.split(path)[0][:-5], 'pose', '000_000.json'), 'rb') as f:
            tf_param = json.load(f)
        smpl_param = np.concatenate([np.array(tf_param['scale']).reshape(1, -1), np.array(tf_param['center'])[None], 
                    smpl_param_data['global_orient'], smpl_param_data['body_pose'].reshape(1, -1), smpl_param_data['betas']], axis=1)
    elif smpl_type == 'smplx':

        tf_param = np.load(os.path.join(os.path.dirname(os.path.dirname(path)), 'scale_offset.npy'), allow_pickle=True).item()
        # smpl_param = np.concatenate([np.array([tf_param['scale']]).reshape(1, -1), tf_param['offset'].reshape(1, -1), 
        smpl_param = np.concatenate([np.array([[1]]), np.array([[0,0,0]]), 
                    np.array(smpl_param_data['global_orient']).reshape(1, -1), np.array(smpl_param_data['body_pose']).reshape(1, -1), 
                    np.array(smpl_param_data['betas']).reshape(1, -1), np.array(smpl_param_data['left_hand_pose']).reshape(1, -1), np.array(smpl_param_data['right_hand_pose']).reshape(1, -1),
                    np.array(smpl_param_data['jaw_pose']).reshape(1, -1), np.array(smpl_param_data['leye_pose']).reshape(1, -1), np.array(smpl_param_data['reye_pose']).reshape(1, -1), 
                    np.array(smpl_param_data['expression']).reshape(1, -1)], axis=1)
    else:
        assert False
    
    return torch.from_numpy(smpl_param.astype(np.float32)).reshape(-1)

def _to_float_pair(value, default):
    if value is None:
        value = default
    if isinstance(value, (ListConfig, list, tuple)):
        if len(value) != 2:
            raise ValueError(f"Expected a 2-value range, got {value}")
        return float(value[0]), float(value[1])
    value = float(value)
    return value, value

def sample_scan_color_aug_params(
    enabled=False,
    prob=0.0,
    brightness=(0.9, 1.1),
    contrast=(0.8, 1.25),
    saturation=(0.8, 1.25),
    local_contrast=(0.0, 0.12),
    sharpness=(0.0, 0.18),
):
    if not enabled or random.random() >= float(prob):
        return None
    return {
        "brightness": random.uniform(*brightness),
        "contrast": random.uniform(*contrast),
        "saturation": random.uniform(*saturation),
        "local_contrast": random.uniform(*local_contrast),
        "sharpness": random.uniform(*sharpness),
    }

def apply_scan_color_augmentation(image, params):
    """Color/detail augmentation for scan-domain RGB tensors in HWC [0, 1]."""
    if params is None:
        return image
    img = image.float().clamp(0.0, 1.0)
    original = img
    foreground = (original < 0.985).any(dim=-1, keepdim=True).float()

    img = img * params["brightness"]
    gray = (img[..., 0:1] * 0.299 + img[..., 1:2] * 0.587 + img[..., 2:3] * 0.114)
    img = gray + (img - gray) * params["saturation"]

    denom = foreground.sum(dim=(0, 1), keepdim=True).clamp_min(1.0)
    mean = (img * foreground).sum(dim=(0, 1), keepdim=True) / denom
    img = (img - mean) * params["contrast"] + mean

    chw = img.permute(2, 0, 1).unsqueeze(0)
    if params["local_contrast"] > 0:
        blur = F.gaussian_blur(chw, kernel_size=[9, 9], sigma=[2.0, 2.0])
        chw = chw + (chw - blur) * params["local_contrast"]
    if params["sharpness"] > 0:
        blur = F.gaussian_blur(chw, kernel_size=[3, 3], sigma=[0.8, 0.8])
        chw = chw + (chw - blur) * params["sharpness"]
    img = chw.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0)
    return img * foreground + original * (1.0 - foreground)


class AvatarDataset(Dataset):
    def __init__(self,
                 data_prefix,
                 code_dir=None,
                #  code_only=False,
                 load_imgs=True,
                 load_norm=False,
                 specific_observation_idcs=None,
                 specific_observation_num=None,
                 first_is_front=False, # yy add  # If True, it will returns a random sampled batch with the front view in the first place
                 better_range=False, # yy add  # If True, the views will not be fully random, but will be selected by a better skip
                 fixed_views=False, # <<< (Deterministic selection)
                 if_include_video_ref_img= False,# yy add Define a variable to indicate whether to include reference images from the video
                 prob_include_video_ref_img= 0.2, # yy add Define a variable to specify the probability
                 allow_k_angles_near_the_front = 0, # yy add, if value > 0, the front view will be allowed to be selected from the range of [front_view - allow_k_angles_near_the_front, front_view + allow_k_angles_near_the_front]
                #  num_test_imgs=0, 
                 if_use_swap_face_v1=False, # yy add, if True, use the swap face v1
                 random_test_imgs=False,
                 scene_id_as_name=False,
                 cache_path=None,
                 cache_repeat=None, # be the same length with the cache_path
                 test_pose_override=None,
                 num_train_imgs=-1,
                 load_cond_data=True,
                 load_test_data=True, 
                 max_num_scenes=-1,  # for debug or testing
                #  radius=0.5,
                 radius=1.0,
                 img_res=[640, 896],
                 target_img_res=None, # <<<:
                 test_mode=False,
                 step=1,  # only for debug & visualization purpose
                 crop=False, # randomly crop the image with upper body inputs
                 # GT UV
                 gt_uv_dir=None,           # GT UV
                 load_gt_uv=False,         # GT UV
                 gt_uv_suffix=".pt",       # GT UV
                 scan_color_aug=False,
                 scan_color_aug_prob=0.8,
                 scan_brightness_range=(0.90, 1.12),
                 scan_contrast_range=(0.80, 1.30),
                 scan_saturation_range=(0.80, 1.35),
                 scan_local_contrast_range=(0.0, 0.12),
                 scan_sharpness_range=(0.0, 0.18),
                 ):
        super(AvatarDataset, self).__init__()
        self.data_prefix = data_prefix
        self.code_dir = code_dir
        # self.code_only = code_only
        self.load_imgs = load_imgs
        self.load_norm = load_norm
        self.specific_observation_idcs = specific_observation_idcs
        self.specific_observation_num = specific_observation_num
        self.first_is_front = first_is_front
        
        # GT UV
        self.gt_uv_dir = gt_uv_dir
        self.load_gt_uv = load_gt_uv
        self.gt_uv_suffix = gt_uv_suffix
        self.scan_color_aug = bool(scan_color_aug)
        self.scan_color_aug_prob = float(scan_color_aug_prob)
        self.scan_brightness_range = _to_float_pair(scan_brightness_range, (0.90, 1.12))
        self.scan_contrast_range = _to_float_pair(scan_contrast_range, (0.80, 1.30))
        self.scan_saturation_range = _to_float_pair(scan_saturation_range, (0.80, 1.35))
        self.scan_local_contrast_range = _to_float_pair(scan_local_contrast_range, (0.0, 0.12))
        self.scan_sharpness_range = _to_float_pair(scan_sharpness_range, (0.0, 0.18))
        

        self.if_include_video_ref_img= if_include_video_ref_img 
        self.prob_include_video_ref_img = prob_include_video_ref_img
        self.allow_k_angles_near_the_front = allow_k_angles_near_the_front 

        self.better_range = better_range
        self.fixed_views = fixed_views # <<< fixed_views
        
        # self.num_test_imgs = num_test_imgs
        self.random_test_imgs = random_test_imgs
        self.scene_id_as_name = scene_id_as_name
        self.cache_path = cache_path
        self.cache_repeat = cache_repeat
        self.test_pose_override = test_pose_override
        self.num_train_imgs = num_train_imgs
        self.load_cond_data = load_cond_data
        self.load_test_data = load_test_data
        self.max_num_scenes = max_num_scenes
        self.step = step

        self.if_use_swap_face_v1 = if_use_swap_face_v1
        # import ipdb; ipdb.set_trace()

        self.img_res = [int(i) for i in img_res]
        # <<<:
        if target_img_res is None:
            self.target_img_res = self.img_res
        else:
            self.target_img_res = [int(i) for i in target_img_res]
        self.radius = torch.tensor([radius], dtype=torch.float32).expand(3)
        self.center = torch.zeros_like(self.radius)

        self.load_scenes()
        
        self.crop = crop


        self.test_poses = self.test_intrinsics = None

        self.defalut_focal = 1120 #40 * (self.img_res[0]/32) # focal 80mm, sensor 32mm

        self.default_fxy_cxy = torch.tensor([self.defalut_focal, self.defalut_focal,  self.img_res[1]//2, self.img_res[0]//2]).reshape(1, 4)

        self.test_mode = test_mode

        if self.test_mode:
            self.parse_scene = self.parse_scene_test


    def load_gt_uv_feature(self, scene_id):
        'Dataset helper documentation.'
        if not self.load_gt_uv or self.gt_uv_dir is None:
            return None
            
        gt_uv_path = os.path.join(self.gt_uv_dir, f"{scene_id:04d}{self.gt_uv_suffix}")
        
        if not os.path.exists(gt_uv_path):
            print(f"Warning: GT UV file not found: {gt_uv_path}")
            return None
        
        try:
            gt_uv = torch.load(gt_uv_path, map_location='cpu')
            return gt_uv
        except Exception as e:
            print(f"Error loading GT UV from {gt_uv_path}: {e}")
            return None

    def load_scenes(self):

        
        if  isinstance(self.cache_path, ListConfig):

            cache_list = []
            case_num_per_dataset = 1000000000
            for ii, path in enumerate(self.cache_path):
                cache = np.load(path, allow_pickle=True)
                if self.cache_repeat is not None:
                    cache = np.repeat(cache, self.cache_repeat[ii], axis=0)
                print("done loading ", path)
                cache_list.extend(cache[:case_num_per_dataset]) 
            scenes = cache_list
            print(f"=========intialized totally {len(scenes)} scenes===========")

        else:
            if self.cache_path is not None and os.path.exists(self.cache_path):
                scenes = np.load(self.cache_path, allow_pickle=True)
                print("load ", self.cache_path)
            else:
                print(f"{self.cache_path} is not exist")
                raise  FileNotFoundError(f"maybe {self.cache_path} is not exist")
            
        end = len(scenes)
        if self.max_num_scenes >= 0:
            end = min(end, self.max_num_scenes * self.step)
        
        self.scenes = scenes[:end:self.step]
        self.num_scenes = len(self.scenes)
        
    def parse_scene(self, scene_id):
        scene = self.scenes[scene_id]
        input_is_video = False # flag of if the input is video, some operations should be different
        video_ref_img_path = None # <<<

        # print(scene)
        # scene['video_path'] = "./data/examples/demo_video.mp4"
        # scene['image_paths'] = None  # "./data/examples/source_seg.png"
        # import pdb
        # pdb.set_trace()
        # =========== loading the params ===========
        param = np.load(scene['param_path'], allow_pickle=True).item()
        scene.update(param)
        # print(scene.keys())

        # =========== loading the multi-view images ===========
        if scene['image_paths'] is None:
            input_is_video = True
            video_path = scene['video_path']
            try:
                if self.if_use_swap_face_v1:
                    image_paths_or_video = read_frames(scene['video_path'].replace('result.mp4', 'output.mp4'))
                else:
                    image_paths_or_video = read_frames(scene['video_path'])
            except Exception as e:
                print(f"Error: {e}")
                print(f"Error in reading the video : {scene['video_path'].replace('result.mp4', 'output.mp4')}")
                image_paths_or_video = read_frames(scene['video_path'])
            # if 'pose_animate_service_0727' in video_path or 'flux' in video_path:
            #     # move the first to the last
            #     # TODO fixed this bug with a better cameras parameters
            #     image_paths_or_video = image_paths_or_video[1:] + image_paths_or_video[0:1]
        if not input_is_video:
            image_paths_or_video = scene['image_paths']
        scene_name = f"{scene_id:0>4d}" #  image_paths[0].split('/')[-3]
        results = dict(
            scene_id=[scene_id],
            scene_name=
                '{:04d}'.format(scene_id) if self.scene_id_as_name else scene_name,
                # cpu_only=True
                )
        # import pdb; pdb.set_trace()
        # if not self.code_only:
        poses = scene['poses']
        # smpl_params = scene['smpl_params']
        smpl_params = scene['smpl_params']
        current_pose_type = scene.get('pose_type', 'w2c')
        domain_id = 1 if current_pose_type == 'ndc' else 0
        results.update(data_domain_id=torch.tensor(domain_id, dtype=torch.long))
        scan_aug_params = sample_scan_color_aug_params(
            enabled=self.scan_color_aug and current_pose_type == 'w2c',
            prob=self.scan_color_aug_prob,
            brightness=self.scan_brightness_range,
            contrast=self.scan_contrast_range,
            saturation=self.scan_saturation_range,
            local_contrast=self.scan_local_contrast_range,
            sharpness=self.scan_sharpness_range,
        )

        # Implementation note.
        saved_intrinsics = scene.get('intrinsics', None)

        # if input_is_video:
        #     num_imgs = len(video)
        # else:
        num_imgs = len(image_paths_or_video)
        # front_view = num_imgs // 4
        # randonly / specificically select the views of output
        smplx_cam_rotate = smpl_params[4: 7] #get global orient # 1, 3, 63, 10
        # smpl_params[70:80] = torch.rand_like(smpl_params[70:80]); print("error !! need to delete this rand betas in avatarnet:287") # get betas
        front_view = find_front_camera_by_rotation(poses, smplx_cam_rotate) # inputs camera poses and smplx poses
        if self.allow_k_angles_near_the_front > 0:
            allow_n_views_near_the_front =  round(self.allow_k_angles_near_the_front / 360 * num_imgs)
            new_front_view = random.randint(-allow_n_views_near_the_front, allow_n_views_near_the_front) + front_view
            if new_front_view >= num_imgs:
                new_front_view = new_front_view - num_imgs
            elif new_front_view < 0:
                new_front_view = new_front_view + num_imgs
            front_view = new_front_view
            print("changes the front views ranges", front_view, "+-", allow_n_views_near_the_front)

        if self.specific_observation_idcs is None:  ######### if not specify views ########
            # if self.num_train_imgs >= 0:
            #     num_train_imgs = self.num_train_imgs
            # else:
            num_train_imgs = num_imgs
            if self.random_test_imgs: ###### randomly selected images with self.num_train_imgs ######
                cond_inds = random.sample(range(num_imgs), self.num_train_imgs)
            elif self.specific_observation_num: ###### randomly selected "specific_observation_num" images ######
                if self.first_is_front and self.specific_observation_num < 2:
                    # self.specific_observation_num = 2
                    cond_inds =torch.tensor([front_view, front_view]) # first for input, second for supervised
                
                # <<< (Deterministic Selection)
                elif self.fixed_views:
                    if self.first_is_front:
                        num_others = self.specific_observation_num - 2
                        if num_others > 0:
                            # num_others
                            # (0)
                            # /
                            # linspace
                            step = num_imgs / num_others
                            offset = int(step / 2) if step > 1 else 0 # Implementation note.
                            
                            # [offset, offset+step,...]
                            relative_inds = np.linspace(0, num_imgs, num_others, endpoint=False, dtype=int) + offset
                            
                            # front_view
                            cond_inds_others = (torch.from_numpy(relative_inds) + front_view) % num_imgs
                            cond_inds = torch.cat([torch.tensor([front_view, front_view]), cond_inds_others])
                        else:
                            cond_inds = torch.tensor([front_view, front_view])
                    else:
                        # Front
                        relative_inds = np.linspace(0, num_imgs, self.specific_observation_num, endpoint=False, dtype=int)
                        cond_inds = (torch.from_numpy(relative_inds) + front_view) % num_imgs

                elif self.better_range: # select views by a uniform distribution range
                    if self.first_is_front: # must include the front view
                        num_train_imgs = self.specific_observation_num - 2
                    else:
                        num_train_imgs = self.specific_observation_num
                    skip_range = num_imgs//num_train_imgs
                    # select random views from each range of [skip_range] seperate from [0, skip_range, 2*skip_range, ...], 
                    cond_inds = torch.randperm(num_train_imgs) * skip_range\
                            + torch.randint(low=0, high=skip_range, size=[num_train_imgs])
                    if self.first_is_front: # concat [the first view * 2] to the front of cond_inds
                        cond_inds = torch.cat([torch.tensor([front_view, front_view]), cond_inds])
                        
                else: # previous version, random views are sampled
                    cond_inds = torch.randperm(num_imgs)[:self.specific_observation_num]
            else:
                cond_inds = np.round(np.linspace(0, num_imgs - 1, num_train_imgs)).astype(np.int64)
        else:   ######### selected target views ########
            cond_inds = self.specific_observation_idcs


        test_inds = list(range(num_imgs))

        if self.specific_observation_num: # yy note: if specific_observation_num is not None, then remove the test_inds
            test_inds = []
        else:
            for cond_ind in cond_inds:
                test_inds.remove(cond_ind)
        cond_smpl_param_ref = torch.zeros([189])
        if_use_smpl_param_ref = torch.Tensor([1]) # ref smpl,
        if self.load_cond_data and len(cond_inds) > 0:
            # <<<:
            cond_imgs, cond_target_imgs, cond_poses, cond_intrinsics_input, cond_intrinsics_target, cond_img_paths, cond_smpl_param, cond_norm, cond_origin_imgs =\
                gather_imgs(cond_inds, poses, image_paths_or_video, smpl_params, 
                            intrinsics=saved_intrinsics, pose_type=current_pose_type, # Implementation note.
                            load_imgs=self.load_imgs, load_norm=self.load_norm, center=self.center, radius=self.radius,
                            input_is_video=input_is_video, img_res=self.img_res, target_img_res=self.target_img_res,
                            video_path=video_path, scan_color_aug_params=scan_aug_params)

            cond_smpl_param_ref = cond_smpl_param.clone() # the smpl_param_ref for the reference images
            if cond_intrinsics_input.shape[-1] == 3: # the old data format, which contains the value of camera center instead of fxfycxcy
                cond_intrinsics_input = self.default_fxy_cxy.clone().repeat(cond_intrinsics_input.shape[0], 1)
                cond_intrinsics_target = cond_intrinsics_input.clone()
            cond_intrinsics = cond_intrinsics_input
            # import pdb; pdb.set_trace()
            # print("video_path", video_path)
            if input_is_video:
                cond_img_paths = [f"{video_path[:-4]}_{i:0>4d}.png" for i in  range(self.specific_observation_num)] # Replace the .mp4 into index.png
            
            
            if self.if_include_video_ref_img and input_is_video:
                # Implementation note.
                if np.random.rand() < self.prob_include_video_ref_img:
                    if 'ref' in scene:
                        ref_image_path = scene['image_ref']
                        print("ref_image_path",ref_image_path)
                    else:
                        ref_image_path = video_path.replace(".mp4", ".jpg")

                    video_ref_img_path = ref_image_path # <<<

                    # if "flux" in ref_image_path: # temperaturelly supports the inputs from the flux
                    try:
                        # replacement_img_path =  ref_image_path
                        # replacement_img = load_image(ref_image_path) #
                        # cv2.IMREAD_UNCHANGED alpha
                        img = cv2.imread(ref_image_path, cv2.IMREAD_UNCHANGED)
                        assert img is not None, f"img is None, {ref_image_path}"
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = torch.from_numpy(img.astype(np.float32) / 255)  # (h, w, 3)
                        # print("img.shape", img.shape)
                            # print("cond_imgs.shape", cond_imgs.shape)
                        # test_img_paths[0] = ref_image_path
                        # results.update(test_imgs=test_imgs, test_img_paths=test_img_paths)

                        # ======== loading the reference smplx for images ==========
                        load_ref_smplx = False
                        if load_ref_smplx:
                            # if "flux" in ref_image_path:
                            smplx_smplify_path = from_video_to_get_ref_smplx(video_path)
                            # load json and get values
                            with open(smplx_smplify_path) as f:
                                data = json.load(f)

                            RT = torch.concatenate([ torch.Tensor(data['camera']['R']), torch.Tensor(data['camera']['t']).reshape(3,1)], dim=1)
                            RT = torch.cat([RT, torch.Tensor([[0,0,0,1]])], dim=0)


                            intri = torch.Tensor(data['camera']['focal'] + data['camera']['princpt'])

                            intri[[3,2]] = intri[[2,3]]
                            intri = intri * self.default_fxy_cxy[0,-1] / intri[-1]
                            
                            # smpl_param_data
                            # (['root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'lhand_pose', 'rhand_pose', 'expr', 'trans', 'betas_save', 'nlf_smplx_betas', 'camera', 'img_path'])
                            smpl_param_data = data 

                            # Implementation note.
                            global_orient = np.array(smpl_param_data['root_pose']).reshape(1, -1)
                            body_pose = np.array(smpl_param_data['body_pose']).reshape(1, -1)
                            shape = np.array(smpl_param_data['betas_save']).reshape(1, -1)[:, :10]
                            left_hand_pose = np.array(smpl_param_data['lhand_pose']).reshape(1, -1)
                            right_hand_pose = np.array(smpl_param_data['rhand_pose']).reshape(1, -1)

                            # smpl_param_ref = np.concatenate([np.array([[1.]]), np.array(smpl_param_data['trans']).reshape(1,3),
                            #     global_orient,body_pose,
                            #     shape, left_hand_pose, right_hand_pose,
                            #     np.array(smpl_param_data['jaw_pose']).reshape(1, -1), np.array(smpl_param_data['leye_pose']).reshape(1, -1), np.array(smpl_param_data['reye_pose']).reshape(1, -1),
                            #     np.array(smpl_param_data['expr']).reshape(1, -1)[:,:10]], axis=1)


                            cond_poses[0] = RT         # RT
                            cond_intrinsics[0]  = intri   # fxfycxcy
                            cond_smpl_param_ref =  torch.Tensor(smpl_param_ref).reshape(-1)      # 189, combines 
                            if_use_smpl_param_ref = torch.Tensor([1])  # use the smpl_param_ref

                            # overwrite some datas
                            cond_imgs[0] = img
                            cond_img_paths[0] = ref_image_path

                    except (FileNotFoundError, json.JSONDecodeError, KeyError, Exception) as e:
                        # Implementation note.
                        # with open(self.log_file_path, 'a') as log_file:
                        #     log_file.write(f"{datetime.datetime.now()} {video_path} \n  - An error occurred: {str(e)}\n")
                        print(f"An error occurred: {e}")
                        
            ''' randomly crop the first image for augmentation'''
            if self.crop:
                # print("crop", cond_imgs[0].shape)
                if random.random() < 0.5:
                    # cond_imgs[0] = F.crop(cond_imgs[0], 0, 0, 512, 512)
                    crop_imgs = cond_imgs[0]
                    # Implementation note.
                    h, w, _ = crop_imgs.shape

                    # Implementation note.
                    random_offset_head = np.random.randint(-h//7, -h//8)
                    random_offset_body = np.random.randint(-h // 8, h // 8)

                    # head_joint, upper_body_joint
                    head_joint = [ w//2, h//7,]
                    upper_body_joint = [w//2, h//2, ]

                    # Implementation note.
                    head_y = int(head_joint[1]) + random_offset_head
                    body_y = int(upper_body_joint[1]) + random_offset_body

                    # Implementation note.
                    head_y = max(0, min(h, head_y))
                    body_y = max(0, min(h, body_y))

                    # Implementation note.
                    crop_height = body_y - head_y
                    crop_width =int(crop_height * 640 / 896)

                    # Implementation note.
                    start_x = max(0, min(w - crop_width, int(w // 2 - crop_width // 2)))
                    end_x = start_x + crop_width
                    start_y = max(0, head_y)
                    end_y = min(h, body_y)

                    # Implementation note.
                    cropped_img = crop_imgs[start_y:end_y, start_x:end_x]

            
                    padded_img = F.resize(cropped_img.permute(2, 0, 1), [h, w]).permute(1, 2, 0)

                    # save this img for debug
                    # Image.fromarray((padded_img.numpy() * 255).astype(np.uint8)).save(f"debug_crop.png")
                    # rescale the image for augmentation
                    cond_imgs[0] = random_scale_and_crop(padded_img, (0.8,1.2))
                else:
                    cond_imgs[0] = random_scale_and_crop(cond_imgs[0], (0.8,1.1))

            cond_poses_flat = cond_poses.reshape(cond_poses.shape[0], -1)
            cond_cameras = torch.cat([cond_intrinsics, cond_poses_flat], dim=1)
            
            results.update(
                cond_poses=cond_poses,
                cond_poses_w2c=cond_poses,
                cond_intrinsics=cond_intrinsics.to(torch.float32),
                cond_intrinsics_input=cond_intrinsics_input.to(torch.float32),
                cond_intrinsics_target=cond_intrinsics_target.to(torch.float32),
                cond_img_paths=cond_img_paths, 
                cond_smpl_param=cond_smpl_param,
                cond_smpl_param_ref=cond_smpl_param_ref,
                if_use_smpl_param_ref=if_use_smpl_param_ref)
            if cond_imgs is not None:
                results.update(cond_imgs=cond_imgs)
                results.update(cond_target_imgs=cond_target_imgs) # <<<:
                results.update(cond_origin_imgs=cond_origin_imgs) # <<<: results

            if cond_norm is not None:
                results.update(cond_norm=cond_norm)

        if self.load_test_data and len(test_inds) > 0:
            # <<<:
            test_imgs, test_target_imgs, test_poses, test_intrinsics_input, test_intrinsics_target, test_img_paths, test_smpl_param, test_norm, test_origin_imgs =\
                    gather_imgs(test_inds, poses, image_paths_or_video, smpl_params, 
                                intrinsics=saved_intrinsics, pose_type=current_pose_type,# Implementation note.
                                load_imgs=self.load_imgs, load_norm=self.load_norm, center=self.center, radius=self.radius,
                                img_res=self.img_res, target_img_res=self.target_img_res, video_path=video_path,
                                scan_color_aug_params=scan_aug_params)
            
            if test_intrinsics_input.shape[-1] == 3: # the old data format, which contains the value of camera center instead of fxfycxcy
                test_intrinsics_input = self.default_fxy_cxy.clone().repeat(test_intrinsics_input.shape[0], 1)
                test_intrinsics_target = test_intrinsics_input.clone()
            test_intrinsics = test_intrinsics_input

            results.update(
                test_poses=test_poses,
                test_poses_w2c=test_poses,
                test_intrinsics=test_intrinsics,
                test_intrinsics_input=test_intrinsics_input.to(torch.float32),
                test_intrinsics_target=test_intrinsics_target.to(torch.float32),
                test_img_paths=test_img_paths,
                test_smpl_param=test_smpl_param)
            if test_imgs is not None:
                results.update(test_imgs=test_imgs)
                results.update(test_target_imgs=test_target_imgs) # <<<:
                results.update(test_origin_imgs=test_origin_imgs) # <<<: results

            if test_norm is not None:
                results.update(test_norm=test_norm)

        # : GT UV
        if self.load_gt_uv:
            gt_uv_feature = self.load_gt_uv_feature(scene_id)
            if gt_uv_feature is not None:
                results.update(gt_uv_feature=gt_uv_feature)
            
    
        if self.test_pose_override is not None:

            results.update(test_poses=self.test_poses, test_intrinsics=self.test_intrinsics)
        
        # <<<
        if video_ref_img_path:
            results['video_ref_img_path'] = [video_ref_img_path]
        return results

    def __len__(self):
        return self.num_scenes

    def __getitem__(self, scene_id):
        max_retries = min(8, self.num_scenes)
        last_error = None
        for retry in range(max_retries):
            current_id = (scene_id + retry) % self.num_scenes
            try:
                return self.parse_scene(current_id)
            except Exception as e:
                last_error = e
                scene_info = self.scenes[current_id]
                scene_hint = scene_info.get('param_path') or scene_info.get('video_path') or scene_info.get('image_paths')
                print(f"ERROR in parsing scene {current_id}, source={scene_hint}: {repr(e)}")

        raise RuntimeError(
            f"Failed to parse dataset item starting at scene {scene_id} "
            f"after {max_retries} retries. Last error: {repr(last_error)}"
        )
    
    def parse_scene_test(self, scene_id):
        scene = self.scenes[scene_id]
        input_is_video = False # flag of if the input is video, some operations should be different

        
        # =========== loading the params ===========
        param = np.load(scene['param_path'], allow_pickle=True).item()
        scene.update(param)
        # print(scene.keys())
        # import ipdb; ipdb.set_trace()
        if scene['image_paths'] is None:
            input_is_video = True
            video_path = scene['video_path']
            try:
                image_paths_or_video = read_frames(scene['video_path'])
            except Exception as e:
                print(f"Error: {e}")
                print(f"Error in reading the video : {scene['video_path'].replace('result.mp4', 'output.mp4')}")
                image_paths_or_video = read_frames(scene['video_path'])

        if not input_is_video:
            image_paths_or_video = scene['image_paths']
        scene_name = f"{scene_id:0>4d}" #  image_paths[0].split('/')[-3]
        results = dict(
            scene_id=[scene_id],
            scene_name=
                '{:04d}'.format(scene_id) if self.scene_id_as_name else scene_name,
                # cpu_only=True
                )
        
        # if not self.code_only:
        poses = scene['poses']
        smpl_params = scene['smpl_params']

        # if input_is_video:
        #     num_imgs = len(video)
        # else:
        num_imgs = len(image_paths_or_video)
        # front_view = num_imgs // 4
        # randonly / specificically select the views of output
        smplx_cam_rotate = smpl_params[4: 7] #get global orient # 1, 3, 63, 10
        # smpl_params[70:80] = torch.rand_like(smpl_params[70:80]); print("error !! need to delete this rand betas in avatarnet:287") # get betas
        front_view = find_front_camera_by_rotation(poses, smplx_cam_rotate) # inputs camera poses and smplx poses
        if self.allow_k_angles_near_the_front > 0:
            allow_n_views_near_the_front =  round(self.allow_k_angles_near_the_front / 360 * num_imgs)
            new_front_view = random.randint(-allow_n_views_near_the_front, allow_n_views_near_the_front) + front_view
            if new_front_view >= num_imgs:
                new_front_view = new_front_view - num_imgs
            elif new_front_view < 0:
                new_front_view = new_front_view + num_imgs
            front_view = new_front_view
            print("changes the front views ranges", front_view, "+-", allow_n_views_near_the_front)

        num_train_imgs = num_imgs
        test_inds = torch.Tensor( list(range(num_imgs)))
        cond_inds = np.concatenate([np.array([front_view]),test_inds]).astype(np.int64) # first for input, second for supervised
        test_inds = cond_inds.tolist()
        # if self.specific_observation_num: # yy note: if specific_observation_num is not None, then remove the test_inds
        #     test_inds = []
        # else:
        # for cond_ind in cond_inds:
        #     test_inds.remove(cond_ind)
        # cond_inds = cond_inds

        cond_smpl_param_ref = torch.zeros([189])
        if_use_smpl_param_ref = torch.Tensor([1]) # ref smpl,
        if self.load_cond_data and len(cond_inds) > 0:
            # <<<:
            cond_imgs, cond_target_imgs, cond_poses, cond_intrinsics_input, cond_intrinsics_target, cond_img_paths, cond_smpl_param, cond_norm, cond_origin_imgs =\
                gather_imgs(cond_inds, poses, image_paths_or_video, smpl_params, load_imgs=self.load_imgs, load_norm=self.load_norm, center=self.center, radius=self.radius,\
                input_is_video=input_is_video, img_res=self.img_res, target_img_res=self.target_img_res)

            cond_smpl_param_ref = cond_smpl_param.clone() # the smpl_param_ref for the reference images
            if cond_intrinsics_input.shape[-1] == 3: # the old data format, which contains the value of camera center instead of fxfycxcy
                cond_intrinsics_input = self.default_fxy_cxy.clone().repeat(cond_intrinsics_input.shape[0], 1)
                cond_intrinsics_target = cond_intrinsics_input.clone()
            cond_intrinsics = cond_intrinsics_input

            if input_is_video:
                cond_img_paths = [f"{video_path[:-4]}_{i:0>4d}.png" for i in  range(self.specific_observation_num)] # Replace the .mp4 into index.png
            
                    
            
            results.update(
                cond_poses=cond_poses,
                cond_poses_w2c=cond_poses,
                cond_intrinsics=cond_intrinsics.to(torch.float32),
                cond_intrinsics_input=cond_intrinsics_input.to(torch.float32),
                cond_intrinsics_target=cond_intrinsics_target.to(torch.float32),
                cond_img_paths=cond_img_paths, 
                cond_smpl_param=cond_smpl_param,
                cond_smpl_param_ref=cond_smpl_param_ref,
                if_use_smpl_param_ref=if_use_smpl_param_ref)
            if cond_imgs is not None:
                results.update(cond_imgs=cond_imgs)
                results.update(cond_target_imgs=cond_target_imgs) # <<<:
                results.update(cond_origin_imgs=cond_origin_imgs) # <<<:

            if cond_norm is not None:
                results.update(cond_norm=cond_norm)

        if self.load_test_data and len(test_inds) > 0:
            print("input_is_video", input_is_video)
           # <<<:
            test_imgs, test_target_imgs, test_poses, test_intrinsics_input, test_intrinsics_target, test_img_paths, test_smpl_param, test_norm, test_origin_imgs =\
                    gather_imgs(test_inds, poses, image_paths_or_video, smpl_params, load_imgs=self.load_imgs, load_norm=self.load_norm, center=self.center, radius=self.radius,\
                    input_is_video=input_is_video, img_res=self.img_res, target_img_res=self.target_img_res)
    
            if test_intrinsics_input.shape[-1] == 3: # the old data format, which contains the value of camera center instead of fxfycxcy
                test_intrinsics_input = self.default_fxy_cxy.clone().repeat(test_intrinsics_input.shape[0], 1)
                test_intrinsics_target = test_intrinsics_input.clone()
            test_intrinsics = test_intrinsics_input

            results.update(
                test_poses=test_poses,
                test_poses_w2c=test_poses,
                test_intrinsics=test_intrinsics,
                test_intrinsics_input=test_intrinsics_input.to(torch.float32),
                test_intrinsics_target=test_intrinsics_target.to(torch.float32),
                test_img_paths=test_img_paths,
                test_smpl_param=test_smpl_param)
            if test_imgs is not None:
                results.update(test_imgs=test_imgs)
                results.update(test_target_imgs=test_target_imgs) # <<<:
                results.update(test_origin_imgs=test_origin_imgs) # <<<: results

            if test_norm is not None:
                results.update(test_norm=test_norm)

        # resultsGT UV
        if self.load_gt_uv:
            gt_uv_feature = self.load_gt_uv_feature(scene_id)
            if gt_uv_feature is not None:
                results.update(gt_uv_feature=gt_uv_feature)
    
        if self.test_pose_override is not None:
            results.update(test_poses=self.test_poses, test_intrinsics=self.test_intrinsics)
        return results
        
def resize_with_padding(img_pil, target_res, fill_color=(255, 255, 255)):
    'Dataset helper documentation.'
    target_h, target_w = target_res
    original_w, original_h = img_pil.size

    # Implementation note.
    ratio = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * ratio)
    new_h = int(original_h * ratio)

    # Implementation note.
    resized_img = img_pil.resize((new_w, new_h), Image.LANCZOS)

    # Implementation note.
    padded_img = Image.new(img_pil.mode, (target_w, target_h), fill_color)

    # Implementation note.
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    padded_img.paste(resized_img, (paste_x, paste_y))

    return padded_img

# <<<: gather_imgs
def gather_imgs(
    img_ids,
    poses,
    image_paths_or_video,
    smpl_params,
    intrinsics=None,
    pose_type='w2c',
    load_imgs=True,
    load_norm=False,
    center=None,
    radius=None,
    input_is_video=False,
    img_res=None,
    target_img_res=None,
    video_path=None,
    scan_color_aug_params=None,
):
    model_imgs_list = [] if load_imgs else None
    target_imgs_list = [] if load_imgs else None
    norm_list = [] if load_norm else None
    poses_list = []
    cam_centers_list = []
    img_paths_list = []
    origin_imgs_list = [] # <<<:

    input_intrinsics_list = []
    target_intrinsics_list = []

    # (3, 3)
    base_fx, base_fy, base_cx, base_cy = None, None, None, None
    if intrinsics is not None:
        if isinstance(intrinsics, np.ndarray):
            intrinsics = torch.from_numpy(intrinsics)
        base_fx = intrinsics[0, 0]
        base_fy = intrinsics[1, 1]
        base_cx = intrinsics[0, 2]
        base_cy = intrinsics[1, 2]

    if target_img_res is None:
        target_img_res = img_res

    # <<<: jpg origin_img
    origin_img_tensor = None
    if input_is_video and video_path is not None:
        jpg_path = video_path.replace(".mp4", ".jpg")
        if os.path.exists(jpg_path):
            try:
                origin_img_cv = cv2.imread(jpg_path, cv2.IMREAD_UNCHANGED)
                if origin_img_cv is not None:
                    if origin_img_cv.shape[2] == 4:
                        origin_img_cv[origin_img_cv[..., 3] == 0] = [255, 255, 255, 255]
                    origin_img_cv = origin_img_cv[..., :3]
                    origin_img_cv = cv2.cvtColor(origin_img_cv, cv2.COLOR_BGR2RGB)
                    
                    # (img_res)
                    # resize_with_padding
                    origin_img_pil = Image.fromarray(origin_img_cv)
                    origin_img_resized = origin_img_pil.resize((img_res[1], img_res[0]), Image.LANCZOS)
                    
                    origin_img_tensor = torch.from_numpy(np.array(origin_img_resized, dtype=np.float32) / 255.)
                else:
                    print(f"Warning: Failed to load jpg image {jpg_path}")
            except Exception as e:
                print(f"Error loading jpg image {jpg_path}: {e}")
        else:
            # print(f"Warning: jpg image not found at {jpg_path}")
            pass

    for img_id in img_ids:
        pose = poses[img_id][0]
        cam_centers_list.append((poses[img_id][1]).to(torch.float)) # (C)
        c2w = pose.to(torch.float)
        # Implementation note.
        if pose_type == 'w2c':
            # A: World-to-Camera (Gaussian Splatting)
            w2c_tensor = torch.linalg.inv(c2w)
            poses_list.append(w2c_tensor)
            
        elif pose_type == 'ndc':
            # B: NDC / (NeRF / Avatar)
            # center radius tensor
            cam_to_ndc = torch.cat(
                [c2w[:3, :3], (c2w[:3, 3:] - center[:, None]) / radius[:, None]], dim=-1)
            poses_list.append(
                torch.cat([
                    cam_to_ndc,
                    cam_to_ndc.new_tensor([[0.0, 0.0, 0.0, 1.0]])
                ], dim=-2))
        else:
            raise ValueError(f"Unknown pose_type: {pose_type}")
        
        if load_imgs:
            if input_is_video:
                img_array = image_paths_or_video[img_id]
                mask_white = np.all(img_array[:,:,:3] > 250, axis=-1, keepdims=False)
                img_array[mask_white] = [255, 255, 255]
                img_pil = Image.fromarray(img_array)
                img_paths_list.append(f"frame_{img_id:04d}")
            else:
                img_path = image_paths_or_video[img_id]
                img_paths_list.append(img_path)
                img_cv = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
                if img_cv is None:
                    print(f"Warning: Failed to load image {img_path}. Skipping.")
                    continue
                if img_cv.shape[2] == 4:
                    img_cv[img_cv[..., 3] == 0] = [255, 255, 255, 255]
                img_cv = img_cv[..., :3]
                img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_cv)

            # Implementation note.
            original_w, original_h = img_pil.size

            # Implementation note.
            img_model = img_pil.resize((img_res[1], img_res[0]), Image.LANCZOS)
            img_model = torch.from_numpy(np.array(img_model, dtype=np.float32) / 255.)
            img_model = apply_scan_color_augmentation(img_model, scan_color_aug_params)
            model_imgs_list.append(img_model)

            # Implementation note.
            img_target = img_pil.resize((target_img_res[1], target_img_res[0]), Image.LANCZOS)
            img_target = torch.from_numpy(np.array(img_target, dtype=np.float32) / 255.)
            img_target = apply_scan_color_augmentation(img_target, scan_color_aug_params)
            target_imgs_list.append(img_target)
            # target_img_res
            if base_fx is not None:
                input_h, input_w = img_res
                target_h, target_w = target_img_res
                input_ratio_x = input_w / original_w
                input_ratio_y = input_h / original_h
                target_ratio_x = target_w / original_w
                target_ratio_y = target_h / original_h

                input_intrinsics_list.append(torch.tensor([
                    base_fx * input_ratio_x,
                    base_fy * input_ratio_y,
                    base_cx * input_ratio_x,
                    base_cy * input_ratio_y,
                ], dtype=torch.float32))
                target_intrinsics_list.append(torch.tensor([
                    base_fx * target_ratio_x,
                    base_fy * target_ratio_y,
                    base_cx * target_ratio_x,
                    base_cy * target_ratio_y,
                ], dtype=torch.float32))

            # <<<: origin_img
            # origin_img img_model /
            if origin_img_tensor is not None:
                origin_imgs_list.append(origin_img_tensor)
            else:
                # jpg origin_img (append None)
                # jpg
                origin_imgs_list.append(model_imgs_list[-1]) 

        if load_norm: # have not support the input type is video
            norm = cv2.imread(image_paths_or_video[img_id].replace('rgb', 'norm'), cv2.IMREAD_UNCHANGED)
            norm = cv2.cvtColor(norm, cv2.COLOR_BGR2RGB)
            norm = torch.from_numpy(norm.astype(np.float32) / 255)
            norm_list.append(norm)

    poses_list = torch.stack(poses_list, dim=0)  # (n, 4, 4) - W2C
    cam_centers_list = torch.stack(cam_centers_list, dim=0)
    # Implementation note.
    if len(input_intrinsics_list) > 0:
        input_intrinsics_tensor = torch.stack(input_intrinsics_list, dim=0).float()
        target_intrinsics_tensor = torch.stack(target_intrinsics_list, dim=0).float()
    else:
        input_intrinsics_tensor = cam_centers_list
        target_intrinsics_tensor = cam_centers_list

    if load_imgs:
        model_imgs_list = torch.stack(model_imgs_list, dim=0)  # (n, h, w, 3)
        target_imgs_list = torch.stack(target_imgs_list, dim=0) # (n, h_t, w_t, 3)
        origin_imgs_list = torch.stack(origin_imgs_list, dim=0) # <<<: stack origin_imgs

    if load_norm:
        norm_list = torch.stack(norm_list, dim=0)
    return model_imgs_list, target_imgs_list, poses_list, input_intrinsics_tensor, target_intrinsics_tensor, img_paths_list, smpl_params, norm_list, origin_imgs_list


from scipy.spatial.transform import Rotation as R
def calculate_angle(vector1, vector2):
    unit_vector1 = vector1 / torch.linalg.norm(vector1)
    unit_vector2 = vector2 / torch.linalg.norm(vector2)
    dot_product = torch.dot(unit_vector1, unit_vector2)
    angle = torch.arccos(dot_product)
    return angle
def axis_angle_to_rotation_matrix(axis_angle):
    if_input_is_torch = torch.is_tensor(axis_angle)
    if if_input_is_torch:
        dtype_torch = axis_angle.dtype
        axis_angle = axis_angle.numpy()
        
    r = R.from_rotvec(axis_angle)
    rotation_matrix = r.as_matrix()
    if if_input_is_torch:
        rotation_matrix = torch.from_numpy(rotation_matrix).to(dtype_torch)

    return rotation_matrix
# def find_front_camera_by_global_orient(global_orient, camera_direction):
# front_direction = np.array([0, 0, -1]) #
#     min_angle = float('inf')
#     front_camera_idx = -1

#     for idx, global_orient in enumerate(global_orient_list):
        

#         angle = calculate_angle(body_direction, front_direction)
#         if angle < min_angle:
#             min_angle = angle
#             front_camera_idx = idx

#     return front_camera_idx
def find_front_camera_by_rotation(poses, global_orient_human):
    # front_direction = global_orient_human #
    rotation_matrix = axis_angle_to_rotation_matrix(global_orient_human)
    front_direction = rotation_matrix @ torch.Tensor([0, 0, -1])  # Implementation note.
    min_angle = float('inf')
    front_camera_idx = -1

    for idx, pose in enumerate(poses):
        rotation_matrix = pose[0][:3, :3]
        camera_direction = rotation_matrix @ torch.Tensor([0, 0, 1])  # Implementation note.
        angle = calculate_angle(camera_direction, front_direction).to(camera_direction.dtype)
        if angle < min_angle:
            min_angle = angle
            front_camera_idx = idx

    return front_camera_idx

def read_frames(video_path):
    container = av.open(video_path)

    video_stream = next(s for s in container.streams if s.type == "video")
    frames = []
    for packet in container.demux(video_stream):
        for frame in packet.decode():
            # image = Image.frombytes(
            #     "RGB",
            #     (frame.width, frame.height),
            #     frame.to_rgb().to_ndarray(),
            # )
            image =  frame.to_rgb().to_ndarray()
            frames.append(image)

    return frames


def prepare_camera( resolution_x, resolution_y, num_views=24, stides=1):
    # resolution_x = 640
    # resolution_y = 896
    import math
    focal_length = 40 #80
    sensor_width = 32

    # # Pyrender
    # camera = pyrender.PerspectiveCamera(yfov=fov, aspectRatio=aspect_ratio)
    focal_length = focal_length * (resolution_y/sensor_width)

    K = np.array(
        [[focal_length, 0, resolution_x//2],
        [0, focal_length, resolution_y//2],
        [0, 0, 1]]
    )
    # print("update!! the camera intrisic is error 0819")
    def look_at(camera_position, target_position, up_vector):  # colmap +z forward, +y down
        forward = -(camera_position - target_position) / np.linalg.norm(camera_position - target_position)
        right = np.cross(up_vector, forward)
        up = np.cross(forward, right)
        return np.column_stack((right, up, forward))
    camera_pose_list = []
    for frame_idx in range(0, num_views, stides):
        # Implementation note.
        camera_dist = 1.5 #3 #1.2 * 2
        phi = math.radians(90)
        theta = (frame_idx / num_views) * math.pi * 2
        camera_location = np.array(
            [camera_dist * math.sin(phi) * math.cos(theta),
            
            camera_dist * math.cos(phi),
            -camera_dist * math.sin(phi) * math.sin(theta),]
            )
        # print(camera_location)
        camera_pose = np.eye(4)
        camera_pose[:3, 3] = camera_location
        # print("camera_location", camera_location)

        # from smplx import look_at


        # Implementation note.
        camera_position = camera_location
        target_position = np.array([0.0, 0.0, 0.0])

        # Implementation note.
        # up_vector = np.array([0.0, 1.0, 0.0])
        up_vector = np.array([0.0, -1.0, 0.0]) # colmap
        rotation_matrix = look_at(camera_position, target_position, up_vector)

        # Implementation note.
        camera_pose[:3, :3] = rotation_matrix
        camera_pose[:3, 3] = camera_position
        camera_pose_list.append(camera_pose)
    return K, camera_pose_list


def from_video_to_get_ref_smplx(video_path):
    # Implementation note.
    video_dir = os.path.dirname(video_path)
    video_name = video_dir.split("/")[-1] # Implementation note.
    
    # smplify
    if "flux" in video_dir:
        smplify_dir = video_dir.replace('/videos/', '/smplx_smplify/')
    elif "DeepFashion" in video_dir:
        smplify_dir = video_dir.replace('/video/', '/smplx_smplify/').replace("A_pose_", "")
    
    # #
    # video_name = os.path.splitext(video_file)[0]
    
    # JSON
    if smplify_dir[-1] == '/': smplify_dir = smplify_dir[:-1]
    json_path = smplify_dir+".json" #os.path.join(smplify_dir, f"{video_name}.json")
    
    return json_path

def random_scale_and_crop(image: torch.Tensor, scale_range=(0.8, 1.2)) -> torch.Tensor:
    """
    Randomly scale the input image and crop/pad to maintain original size.

    Args:
        image: Input image tensor of shape [H, W, 3]
        scale_range: Range for scaling factor, default (0.8, 1.2)

    Returns:
        Scaled and cropped/padded image tensor of shape [H, W, 3]
    """
    is_numpy = False
    if not torch.is_tensor(image):
        image = torch.from_numpy(image)
        is_numpy = True
    # Implementation note.
    h, w = image.shape[:2]

    # Implementation note.
    scale_factor = random.uniform(*scale_range)

    # Implementation note.
    new_h = int(h * scale_factor)
    new_w = int(w * scale_factor)

    # torchvision.transforms.functional.resize
    scaled_image = F.resize(image.permute(2, 0, 1), [new_h, new_w]).permute(1, 2, 0)

    # Implementation note.
    if new_h > h or new_w > w:
        top = (new_h - h) // 2
        left = (new_w - w) // 2
        scaled_image = scaled_image[top:top + h, left:left + w]
    else:
        # Implementation note.
        padded_image = torch.ones((h, w, 3), dtype=image.dtype)
        top = h-new_h # (h - new_h) // 2 # H
        left = (w - new_w) // 2
        padded_image[top:top + new_h, left:left + new_w] = scaled_image
        scaled_image = padded_image
    if is_numpy:
        scaled_image = scaled_image.numpy()
    return scaled_image

        

if __name__ == "__main__":


    import os

          

    params = {
        "data_prefix": None,
        "cache_path":  ListConfig([ 
            "./processed_data/deepfashion_train_145_local.npy",
            "./processed_data/flux_batch1_5000_train_145_local.npy"
        ]),
        "specific_observation_num": 5,
        "better_range": True,
        "first_is_front": True,
        "if_include_video_ref_img": True,
        "prob_include_video_ref_img": 0.5,
        "img_res": [4096, 4096] ,
        "target_img_res": [896, 640],
        'test_mode': True
    }

    data = AvatarDataset(**params)

    sample = data[0]
    print(sample.keys())


    import os
    import torch.distributed as dist

    os.environ['RANK'] = '0'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'

    dist.init_process_group(backend='nccl', rank=0, world_size=1)


    # test the batch loader
    from torch.utils.data import DataLoader
    dataloader = DataLoader(data, batch_size=10, shuffle=True, collate_fn=custom_collate_fn)


    from torch.utils.data.distributed import DistributedSampler
    import webdataset as wds
    # sampler = DistributedSampler(data) # training  is true!~
    sampler = None
    dataloader = wds.WebLoader(data, batch_size=10, num_workers=1, shuffle=False, sampler=sampler,  )

        
    try:
        for i, batch in enumerate(dataloader):
            # print(batch.keys())
            break
    except Exception as e:
        import traceback
        print("Caught an exception during dataloader iteration:")
        traceback.print_exc()
