import os
import cv2
import time
import math

import einops
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

import hydra
from omegaconf import OmegaConf
from safetensors.torch import load_file

from dino2.extractor_dino import ViTExtractor
from aspanformer.utils.misc import lower_config
from aspanformer.config.default import get_cfg_defaults
from aspanformer.ASpanFormer.aspanformer import ASpanFormer 
from sam2.sam2_image_predictor import SAM2ImagePredictor
import perception_models.core.vision_encoder.pe as pe
import perception_models.core.vision_encoder.transforms as transforms

from utils.general import load_rgb



class EasySAM2:
    def __init__(self):
        self.name = 'sam2'
        self.model = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large")

    def mask(self, img, sam_keypoints, print_time=False):
        t_start = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.model.set_image(img)
            masks, scores, logits = self.model.predict(
                point_coords=sam_keypoints,
                point_labels=np.ones(len(sam_keypoints)),
                multimask_output=True
            )
        masks = masks[np.argmax(scores)]
        if print_time:
            print(f'Mask extracted in {time.time() - t_start}s')
        return masks


class EasyASpanFormer:
    allowed_modes = ['indoor', 'outdoor']

    def __init__(self, mode='indoor'):
        self.name = 'aspanformer'

        # Checks
        assert mode in self.allowed_modes, f'mode={mode} not in {self.allowed_modes}.'

        # Load Config
        config = get_cfg_defaults()
        config.merge_from_file(f'aspanformer/config/aspan/{mode}/aspan_test.py')
        _config = lower_config(config)

        # Load ASpanFormer
        state_dict = torch.load(f'aspanformer/checkpoints/{mode}.ckpt', map_location='cpu')['state_dict']
        matcher = ASpanFormer(config=_config['aspan'])
        matcher.load_state_dict(state_dict,strict=False)
        matcher.cuda(), matcher.eval()
        
        # Attributes
        self.mode = mode
        self.img_size = 1024
        self.model = matcher

    def preprocess_img(self, img):
        h, w = img.shape[0], img.shape[1]
        img = cv2.resize(img, (int(w * self.img_size / max(h, w)), int(h * self.img_size / max(h, w))))
        return img

    def find_correspondences(self, img_source, img_target):
        # Format input data
        img_source_g, img_target_g = cv2.cvtColor(img_source, cv2.COLOR_RGB2GRAY), cv2.cvtColor(img_target, cv2.COLOR_RGB2GRAY)
        img_source_g, img_target_g = self.preprocess_img(img_source_g), self.preprocess_img(img_target_g)
        data = {
            'image0': torch.from_numpy(img_source_g / 255.)[None,None].cuda().float(),
            'image1': torch.from_numpy(img_target_g / 255.)[None,None].cuda().float()
        }

        # Run matcher
        with torch.no_grad():   
            self.model(data, online_resize=True)
            kp1, kp2 = data['mkpts0_f'].cpu().numpy(), data['mkpts1_f'].cpu().numpy()

        # Resize the keypoints to be the correct scale (undoing the resizing)
        kp1[:, 0] = kp1[:, 0] * img_source.shape[0] / img_source_g.shape[0]
        kp1[:, 1] = kp1[:, 1] * img_source.shape[1] / img_source_g.shape[1]
        kp2[:, 0] = kp2[:, 0] * img_source.shape[0] / img_source_g.shape[0]
        kp2[:, 1] = kp2[:, 1] * img_source.shape[1] / img_source_g.shape[1]

        return kp1.astype(int), kp2.astype(int)


class EasyCleanDIFT:
    allowed_feature_keys = ['us4', 'us5', 'us6', 'us7', 'us8', 'us9', 'us10']

    def __init__(self, init_image_path=os.path.join('data', 'init', 'psyduck.jpg'), feature_key='us6'):
        self.name = 'cleandift'

        # checks
        assert feature_key in self.allowed_feature_keys, f'feature_key={feature_key} not in {self.allowed_feature_keys}.'

        # clear cache
        torch.cuda.empty_cache()

        # load cleanDIFT model
        config_dir = "configs"
        cfg_model = OmegaConf.load(os.path.join(config_dir, 'sd21_feature_extractor.yaml'))['model']        
        cfg_model = hydra.utils.instantiate(cfg_model)
        model = cfg_model.cuda().bfloat16()

        # load cleanDIFT weights        
        ckpt_pth = hf_hub_download(repo_id="CompVis/cleandift", filename="cleandift_sd21_full.safetensors")
        print(f"Downloaded weights file saved at: {ckpt_pth}")
        state_dict = load_file(ckpt_pth)
        model.load_state_dict(state_dict, strict=True)
        model = model.eval()

        # attributes
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.img_size = 768
        self.feature_key = feature_key

        # run the model once so that subsequent runs are fast
        print('running the model once to speed up successive runs')
        img, _, _, _ = load_rgb(init_image_path)
        img = self.get_features(img)
        print('done')

    def preprocess_img(self, img):
        img = torch.from_numpy(img).to('cuda', dtype=torch.bfloat16) * 2 - 1      # (H, W, C)
        img = img.permute(2, 0, 1).unsqueeze(0)                 # (C, H, W)
        img = F.interpolate(img, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        return img.bfloat16()

    def get_features(self, img, caption='A photo of an object', print_time=False):        
        t_start = time.time()
        h, w, _ = img.shape
        
        # preprocess img
        img = self.preprocess_img(img)        
        with torch.no_grad():                            
            features = self.model.get_features(img, [caption], t=None, feat_key=self.feature_key)
            torch.cuda.empty_cache()
        
        # pad features from different layers with zeros so that they all have same dim_features                
        features =  F.interpolate(
            features, 
            (h, w), 
            mode="bilinear"
        )    # (n_features, dim_features, h, w)
        
        # print time
        if print_time:
            print(f'features extracted in {time.time() - t_start}s')
        return features

    def get_target_features_sim(self, source_features, target_features, source_keypoints):
        # Process source features
        source_point_features = source_features[:, :, source_keypoints[:, 1], source_keypoints[:, 0]]       # n_features, dim_features, n_keypoints
        source_point_features_norm = source_point_features / source_point_features.norm(p=2, dim=1, keepdim=True)
        source_point_features_norm = source_point_features_norm.to(self.device)   # push to gpu
        # shape of source_point_feats_norm = (nf, df, nk)

        # Process target features
        target_features_norm_flat = einops.rearrange(target_features / target_features.norm(p=2, dim=1, keepdim=True), 'nf df h w -> nf df (h w)')
        target_features_norm_flat = target_features_norm_flat.to(self.device)   # push to gpu
        # shape of target_features_norm_flat = (nf df (h w))        

        # Compute similarity on gpu (@ operation is very fast on gpu)
        target_features_sims = source_point_features_norm.permute(0, 2, 1) @ target_features_norm_flat     # (nf, nk, (h w)) = (nf, nk, df) @ (nf df (h w))  
        target_features_sims = target_features_sims.cpu()       # push to cpu
        return target_features_sims
    
    def normalise_features_sims(self, features_sims):
        min_values = features_sims.min(dim=-1)[0].unsqueeze(-1)      # min object has 'values' and 'indices'. [0] selects the values
        max_values = features_sims.max(dim=-1)[0].unsqueeze(-1)      # min object has 'values' and 'indices'. [0] selects the values
        features_sims_normalised = (features_sims - min_values) / (max_values - min_values)
        return features_sims_normalised     # (nf, nk, (h w))

    def find_correspondences(self, source_features, target_features, source_keypoints, h, w, print_time=False):        
        t_start = time.time()

        # convert keypoints to torch tensor
        source_keypoints = torch.tensor(source_keypoints).long()
        
        # get normalised target features similarities of shape (nf, nk, (h w))
        target_features_sims = self.get_target_features_sim(source_features, target_features, source_keypoints)
        target_features_sims_normalised = self.normalise_features_sims(target_features_sims.squeeze(0))
        
        # argmax the consensus masked target similarities and convert to target keyponits
        match_indices = target_features_sims_normalised.argmax(axis=-1)        
        target_keypoints = torch.stack(torch.unravel_index(match_indices, (h, w))).T       # (nk, 2)
        target_keypoints = torch.flip(target_keypoints, dims=[1])      # need to swap x and y to go from indices to pixels

        if print_time:
            print(f'correspondence took {time.time() - t_start}s')
        return target_keypoints.numpy()


class EasyDino:
    def __init__(self):

        # attributes
        self.name = 'dino'
        self.layer = 11
        self.stride = 14        
        self.facet ='token'
        self.img_size = 840
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # load dino
        self.model = ViTExtractor('dinov2_vitb14', self.stride, device=self.device)   

        # computed attributes
        self.patch_size = self.model.model.patch_embed.patch_size[0]
        self.num_patches = int(self.patch_size / self.stride * (self.img_size // self.patch_size - 1) + 1)
        
    def preprocess_img(self, img_pil):
        original_width, original_height = img_pil.size
        original_channels = len(img_pil.getbands())
        
        if original_channels == 1:
            canvas = np.zeros([self.img_size, self.img_size], dtype=np.uint8)
        else:
            canvas = np.zeros([self.img_size, self.img_size, 3], dtype=np.uint8)
        if original_height <= original_width:            
            img_pil = img_pil.resize((self.img_size, int(np.around(self.img_size * original_height / original_width))), Image.Resampling.LANCZOS)
            width, height = img_pil.size
            img_pil = np.asarray(img_pil)
            canvas[(width - height) // 2: (width + height) // 2] = img_pil
        else:            
            img_pil = img_pil.resize((int(np.around(self.img_size * original_width / original_height)), self.img_size), Image.Resampling.LANCZOS)
            width, height = img_pil.size
            img_pil = np.asarray(img_pil)
            canvas[:, (height - width) // 2: (height + width) // 2] = img_pil
                
        canvas = Image.fromarray(canvas)
        dino_input = self.model.preprocess_pil(canvas)
        return dino_input

    def get_features_list(self, img_pil_list, print_time=False):
        t_start = time.time()
        bs = len(img_pil_list)
        with torch.no_grad():
            dino_input = torch.vstack([self.preprocess_img(img_pil) for img_pil in img_pil_list]).to(self.device)
            
            # run dino model                                 
            feature = self.model.extract_descriptors(dino_input, self.layer, self.facet)
                    
            # normalize the features
            feature = feature.squeeze(1)
            feature = feature / feature.norm(dim=-1, keepdim=True)       # (bs, num_patches*num_patches, feature_dim)

        # reshape to (bs, feature_dim, num_patches, num_patches)
        feature = feature.permute(0, 2, 1).reshape(bs, feature.shape[-1], self.num_patches, self.num_patches)

        # upsample to original image_resolution
        feature_upsampled = F.interpolate(feature, tuple(reversed(img_pil_list[0].size)), mode="bilinear")

        # print time
        if print_time:
            print(f'features extracted in {time.time() - t_start}s')
        return feature_upsampled      

    def get_features(self, img_pil, print_time=False):        
        t_start = time.time()

        with torch.no_grad():
            # run dino model
            dino_input = self.preprocess_img(img_pil).to(self.device)
            feature = self.model.extract_descriptors(dino_input, self.layer, self.facet)
                    
            # normalize the features
            feature = feature.squeeze(0).squeeze(0)
            feature = feature / feature.norm(dim=-1, keepdim=True)       # (num_patches*num_patches, dim)

        # reshape to (feature_dim, num_patches, num_patches)
        feature = feature.permute(1, 0).reshape(feature.shape[-1], self.num_patches, self.num_patches)
        
        # upsample to original image_resolution
        feature_upsampled = F.interpolate(feature.unsqueeze(0), tuple(reversed(img_pil.size)), mode="bilinear")

        # print time
        if print_time:
            print(f'features extracted in {time.time() - t_start}s')
        return feature_upsampled      

    def get_target_features_sim(self, source_features, target_features, source_keypoints):
        # Process source features
        source_point_features = source_features[:, :, source_keypoints[:, 1], source_keypoints[:, 0]]       # n_features, dim_features, n_keypoints
        source_point_features_norm = source_point_features / source_point_features.norm(p=2, dim=1, keepdim=True)
        source_point_features_norm = source_point_features_norm.to(self.device)   # push to gpu
        # shape of source_point_feats_norm = (nf, df, nk)

        # Process target features
        target_features_norm_flat = einops.rearrange(target_features / target_features.norm(p=2, dim=1, keepdim=True), 'nf df h w -> nf df (h w)')
        target_features_norm_flat = target_features_norm_flat.to(self.device)   # push to gpu
        # shape of target_features_norm_flat = (nf df (h w))        

        # Compute similarity on gpu (@ operation is very fast on gpu)
        target_features_sims = source_point_features_norm.permute(0, 2, 1) @ target_features_norm_flat     # (nf, nk, (h w)) = (nf, nk, df) @ (nf df (h w))  
        return target_features_sims
        
    def find_correspondences(self, source_features, target_features, source_keypoints, h, w, print_time=False):
        t_start = time.time()
        
        # convert keypoints to torch tensor
        source_keypoints = torch.tensor(source_keypoints).long()
        
        # get normalised target features similarities of shape (nk, (h w))
        target_features_sims = self.get_target_features_sim(source_features, target_features, source_keypoints).squeeze(0)        
        
        # argmax the consensus masked target similarities and convert to target keyponits
        match_indices = target_features_sims.argmax(axis=-1)        
        target_keypoints = torch.stack(torch.unravel_index(match_indices, (h, w))).T       # (nk, 2)
        target_keypoints = torch.flip(target_keypoints, dims=[1])      # need to swap x and y to go from indices to pixels

        # push to cpu and convert to numpy
        target_keypoints = target_keypoints.cpu().numpy()

        if print_time:
            print(f'correspondence took {time.time() - t_start}s')
        return target_keypoints
    

class EasyPE:
    def __init__(self):
        self.name = 'pe'
        torch.cuda.empty_cache()
        self.model = pe.VisionTransformer.from_config("PE-Spatial-G14-448", pretrained=True)  # Loads from HF
        self.model = self.model.cuda().bfloat16()
        self.preprocess = transforms.get_image_transform(self.model.image_size)
        torch.cuda.empty_cache()


    def get_features_from_img_pil_list(self, img_pil_list, print_time=False):        
        t_start = time.time()
        
        # empty_cache
        torch.cuda.empty_cache()
        
        # process images
        w, h = img_pil_list[0].size
        images = torch.stack([
            self.preprocess(img_pil.convert('RGB')) for img_pil in img_pil_list
        ]).cuda().bfloat16()

        # compute features
        with torch.no_grad():
            features = self.model.forward_features(images)

        # reshape 
        batch_size, n_tokens, dim_features = features.shape
        n_patches = int(math.sqrt(n_tokens))
        features = features.permute(0, 2, 1).reshape(batch_size, dim_features, n_patches, n_patches)

        # pad features from different layers with zeros so that they all have same dim_features
        features =  F.interpolate(
            features,
            (h, w),
            mode="bilinear"
        )    # (n_features, dim_features, h, w)

        # print time
        if print_time:
            print(f'features extracted in {time.time() - t_start}s')
        return features

    def get_target_features_sim(self, source_features, target_features, source_keypoints):
        # push to gpu
        source_features, target_features = source_features.cuda(), target_features.cuda()
        
        # Process source features
        source_point_features = source_features[:, :, source_keypoints[:, 1], source_keypoints[:, 0]]       # n_features, dim_features, n_keypoints
        source_point_features_norm = source_point_features / source_point_features.norm(p=2, dim=1, keepdim=True)
        # shape of source_point_feats_norm = (nf, df, nk)

        # Process target features
        target_features_norm_flat = einops.rearrange(target_features / target_features.norm(p=2, dim=1, keepdim=True), 'nf df h w -> nf df (h w)')
        # shape of target_features_norm_flat = (nf df (h w))

        # Compute similarity on gpu (@ operation is very fast on gpu)
        target_features_sims = source_point_features_norm.permute(0, 2, 1) @ target_features_norm_flat     # (nf, nk, (h w)) = (nf, nk, df) @ (nf df (h w))
        return target_features_sims

    def find_correspondences(self, source_features, target_features, source_keypoints, print_time=False):
        t_start = time.time()
        
        # empty_cache
        torch.cuda.empty_cache()
        h, w = source_features.shape[-2::]
        
        # convert keypoints to torch tensor
        source_keypoints = torch.tensor(source_keypoints).long()

        # get normalised target features similarities of shape (nk, (h w))
        target_features_sims = self.get_target_features_sim(source_features, target_features, source_keypoints).squeeze(0)

        # argmax the consensus masked target similarities and convert to target keypoints
        match_indices = target_features_sims.argmax(axis=-1)
        target_keypoints = torch.stack(torch.unravel_index(match_indices, (h, w))).T       # (nk, 2)
        target_keypoints = torch.flip(target_keypoints, dims=[1])      # need to swap x and y to go from indices to pixels
        
        # push to cpu and convert to numpy
        target_keypoints = target_keypoints.cpu().numpy()

        # print time
        if print_time:
            print(f'correspondence found in {time.time() - t_start}s')
        return target_keypoints
