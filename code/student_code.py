import numpy as np
import cyvlfeat as vlfeat
from utils import *
import os.path as osp
from glob import glob
from random import shuffle
from IPython.core.debugger import set_trace
from sklearn.svm import LinearSVC


def get_positive_features(train_path_pos, feature_params):
    """
    This function should return all positive training examples (faces) from
    36x36 images in 'train_path_pos'. Each face should be converted into a
    HoG template according to 'feature_params'.

    Useful functions:
    -   vlfeat.hog.hog(im, cell_size): computes HoG features

    Args:
    -   train_path_pos: (string) This directory contains 36x36 face images
    -   feature_params: dictionary of HoG feature computation parameters.
        You can include various parameters in it. Two defaults are:
            -   template_size: (default 36) The number of pixels spanned by
            each train/test template.
            -   hog_cell_size: (default 6) The number of pixels in each HoG
            cell. template size should be evenly divisible by hog_cell_size.
            Smaller HoG cell sizes tend to work better, but they make things
            slower because the feature dimensionality increases and more
            importantly the step size of the classifier decreases at test time
            (although you don't have to make the detector step size equal a
            single HoG cell).

    Returns:
    -   feats: N x D matrix where N is the number of faces and D is the template
            dimensionality, which would be (feature_params['template_size'] /
            feature_params['hog_cell_size'])^2 * 31 if you're using the default
            hog parameters.
    """
    # params for HOG computation
    win_size = feature_params.get('template_size', 36)
    cell_size = feature_params.get('hog_cell_size', 6)

    positive_files = glob(osp.join(train_path_pos, '*.jpg'))

    ###########################################################################
    #                           TODO: YOUR CODE HERE                          #
    ###########################################################################
    

    # Number of HoG cells along each dimension
    n_cell = win_size // cell_size

    # HoG feature dimension: 6 x 6 x 31 = 1116
    feature_dim = n_cell * n_cell * 31

    # Initialize feature matrix
    feats = np.zeros(
        (len(positive_files), feature_dim),
        dtype=np.float32
    )

    # Extract HoG features from all positive face images
    for i, image_path in enumerate(positive_files):

        # Load image in grayscale
        image = load_image_gray(image_path)

        # Compute HoG features
        hog_features = vlfeat.hog.hog(
            np.ascontiguousarray(image, dtype=np.float32),
            cell_size
        )

        # Flatten and store the descriptor
        feats[i, :] = hog_features.flatten()


    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return feats

def get_random_negative_features(non_face_scn_path, feature_params, num_samples):
    """
    This function should return negative training examples (non-faces) from any
    images in 'non_face_scn_path'. Images should be loaded in grayscale because
    the positive training data is only available in grayscale (use
    load_image_gray()).

    Useful functions:
    -   vlfeat.hog.hog(im, cell_size): computes HoG features

    Args:
    -   non_face_scn_path: string. This directory contains many images which
            have no faces in them.
    -   feature_params: dictionary of HoG feature computation parameters. See
            the documentation for get_positive_features() for more information.
    -   num_samples: number of negatives to be mined. It is not important for
            the function to find exactly 'num_samples' non-face features. For
            example, you might try to sample some number from each image, but
            some images might be too small to find enough.

    Returns:
    -   N x D matrix where N is the number of non-faces and D is the feature
            dimensionality, which would be (feature_params['template_size'] /
            feature_params['hog_cell_size'])^2 * 31 if you're using the default
            hog parameters.
    """
    # params for HOG computation
    win_size = feature_params.get('template_size', 36)
    cell_size = feature_params.get('hog_cell_size', 6)

    negative_files = glob(osp.join(non_face_scn_path, '*.jpg'))

    ###########################################################################
    #                           TODO: YOUR CODE HERE                          #
    ###########################################################################


    # Extract real HOG features from random non-face patches
    win_size = int(win_size)
    feature_dim = (win_size // cell_size) ** 2 * 31

    rng = np.random.default_rng(42)
    collected_features = []

    # Distribute requested samples across available images
    if len(negative_files) == 0:
        raise ValueError("No negative training images found.")

    samples_per_image = int(np.ceil(num_samples / len(negative_files)))

    for im_filename in negative_files:
        im = load_image_gray(im_filename)
        height, width = im.shape

        if height < win_size or width < win_size:
            continue

        for _ in range(samples_per_image):
            if len(collected_features) >= num_samples:
                break

            x = rng.integers(0, width - win_size + 1)
            y = rng.integers(0, height - win_size + 1)

            patch = im[y:y + win_size, x:x + win_size]

            hog_feature = vlfeat.hog.hog(
                np.ascontiguousarray(patch, dtype=np.float32),
                cell_size
            )

            collected_features.append(hog_feature.flatten())

        if len(collected_features) >= num_samples:
            break

    if collected_features:
        feats = np.vstack(collected_features).astype(np.float32)
    else:
        feats = np.empty((0, feature_dim), dtype=np.float32)


    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return feats

def train_classifier(features_pos, features_neg, C):
    """
    This function trains a linear SVM classifier on the positive and negative
    features obtained from the previous steps. We fit a model to the features
    and return the svm object.

    Args:
    -   features_pos: N X D array. This contains an array of positive features
            extracted from get_positive_feats().
    -   features_neg: M X D array. This contains an array of negative features
            extracted from get_negative_feats().

    Returns:
    -   svm: LinearSVC object. This returns a SVM classifier object trained
            on the positive and negative features.
    """
    ###########################################################################
    #                           TODO: YOUR CODE HERE                          #
    ###########################################################################

  
    # Combine positive and negative HOG features
    X = np.vstack((features_pos, features_neg))

    # Positive examples = +1, negative examples = -1
    y = np.hstack((
        np.ones(features_pos.shape[0]),
        -np.ones(features_neg.shape[0])
    ))

    # Train a linear Support Vector Machine
    svm = LinearSVC(
        C=C,
        dual=False,
        max_iter=10000,
        random_state=42
    )

    svm.fit(X, y)


    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return svm

def mine_hard_negs(non_face_scn_path, svm, feature_params):
    """
    This function is pretty similar to get_random_negative_features(). The only
    difference is that instead of returning all the extracted features, you only
    return the features with false-positive prediction.

    Useful functions:
    -   vlfeat.hog.hog(im, cell_size): computes HoG features
    -   svm.predict(feat): predict features

    Args:
    -   non_face_scn_path: string. This directory contains many images which
            have no faces in them.
    -   feature_params: dictionary of HoG feature computation parameters. See
            the documentation for get_positive_features() for more information.
    -   svm: LinearSVC object

    Returns:
    -   N x D matrix where N is the number of non-faces which are
            false-positive and D is the feature dimensionality.
    """

    # params for HOG computation
    win_size = feature_params.get('template_size', 36)
    cell_size = feature_params.get('hog_cell_size', 6)

    negative_files = glob(osp.join(non_face_scn_path, '*.jpg'))

    ###########################################################################
    #                           TODO: YOUR CODE HERE                          #
    ###########################################################################


    # Hard-negative mining using HOG sliding windows
    from numpy.lib.stride_tricks import sliding_window_view

    template_size = int(win_size // cell_size)
    feature_dim = template_size * template_size * 31

    hard_features = []

    # Scan each non-face training image
    for im_filename in negative_files:

        im = load_image_gray(im_filename)

        if im.shape[0] < win_size or im.shape[1] < win_size:
            continue

        # Compute HOG once per image
        hog_features = vlfeat.hog.hog(
            np.ascontiguousarray(im, dtype=np.float32),
            cell_size
        )

        hog_height, hog_width, hog_channels = hog_features.shape

        if hog_height < template_size or hog_width < template_size:
            continue

        # Extract sliding windows from HOG feature space
        windows = sliding_window_view(
            hog_features,
            (template_size, template_size),
            axis=(0, 1)
        )

        # Reorder to (rows, cols, template_h, template_w, channels)
        windows = np.moveaxis(windows, 2, -1)

        # Flatten windows into feature vectors
        features = windows.reshape(
            -1, feature_dim
        ).astype(np.float32)

        # Find false positives: non-faces predicted as faces
        predictions = svm.predict(features)

        false_positive_features = features[
            predictions == 1
        ]

        if len(false_positive_features) > 0:
            hard_features.append(false_positive_features)

    # Combine all hard-negative features
    if len(hard_features) > 0:
        feats = np.vstack(hard_features).astype(np.float32)
    else:
        feats = np.empty((0, feature_dim), dtype=np.float32)

    
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return feats

def run_detector(test_scn_path, svm, feature_params, verbose=False):
    """
    This function returns detections on all of the images in a given path. You
    will want to use non-maximum suppression on your detections or your
    performance will be poor (the evaluation counts a duplicate detection as
    wrong). The non-maximum suppression is done on a per-image basis. The
    starter code includes a call to a provided non-max suppression function.

    The placeholder version of this code will return random bounding boxes in
    each test image. It will even do non-maximum suppression on the random
    bounding boxes to give you an example of how to call the function.

    Your actual code should convert each test image to HoG feature space with
    a _single_ call to vlfeat.hog.hog() for each scale. Then step over the HoG
    cells, taking groups of cells that are the same size as your learned
    template, and classifying them. If the classification is above some
    confidence, keep the detection and then pass all the detections for an
    image to non-maximum suppression. For your initial debugging, you can
    operate only at a single scale and you can skip calling non-maximum
    suppression. Err on the side of having a low confidence threshold (even
    less than zero) to achieve high enough recall.

    Args:
    -   test_scn_path: (string) This directory contains images which may or
            may not have faces in them. This function should work for the
            MIT+CMU test set but also for any other images (e.g. class photos).
    -   svm: A trained sklearn.svm.LinearSVC object
    -   feature_params: dictionary of HoG feature computation parameters.
        You can include various parameters in it. Two defaults are:
            -   template_size: (default 36) The number of pixels spanned by
            each train/test template.
            -   hog_cell_size: (default 6) The number of pixels in each HoG
            cell. template size should be evenly divisible by hog_cell_size.
            Smaller HoG cell sizes tend to work better, but they make things
            slowerbecause the feature dimensionality increases and more
            importantly the step size of the classifier decreases at test time.
    -   verbose: prints out debug information if True

    Returns:
    -   bboxes: N x 4 numpy array. N is the number of detections.
            bboxes(i,:) is [x_min, y_min, x_max, y_max] for detection i.
    -   confidences: (N, ) size numpy array. confidences(i) is the real-valued
            confidence of detection i.
    -   image_ids: List with N elements. image_ids[i] is the image file name
            for detection i. (not the full path, just 'albert.jpg')
    """
    im_filenames = sorted(glob(osp.join(test_scn_path, '*.jpg')))
    bboxes = np.empty((0, 4))
    confidences = np.empty(0)
    image_ids = []

    # number of top detections to feed to NMS
    topk = 300

    # params for HOG computation
    win_size = feature_params.get('template_size', 36)
    cell_size = feature_params.get('hog_cell_size', 6)
    scale_factor = feature_params.get('scale_factor', 0.65)
    template_size = int(win_size / cell_size)

    for idx, im_filename in enumerate(im_filenames):
        print('Detecting faces in {:s}'.format(im_filename))
        im = load_image_gray(im_filename)
        im_id = osp.split(im_filename)[-1]
        im_shape = im.shape
        # create scale space HOG pyramid and return scores for prediction

        #######################################################################
        #                        TODO: YOUR CODE HERE                         #
        #######################################################################



        # Multiscale sliding-window face detector
        from numpy.lib.stride_tricks import sliding_window_view

        # Collect detections from all image scales
        all_bboxes = []
        all_confidences = []

        # Classifier template: 6 x 6 x 31 for default settings
        svm_template = svm.coef_.reshape(
            template_size, template_size, 31
        ).astype(np.float32)

        bias = float(svm.intercept_[0])

        # Use a low threshold to preserve recall
        confidence_threshold = -0.5

        # Start with the original image
        scale = 1.0

        while True:

            # Resize the original image at the current scale
            scaled_width = int(im_shape[1] * scale)
            scaled_height = int(im_shape[0] * scale)

            if scaled_width < win_size or scaled_height < win_size:
                break

            scaled_im = cv2.resize(
                im,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_LINEAR
            )

            # Compute HOG once for this scale
            hog_features = vlfeat.hog.hog(
                np.ascontiguousarray(
                    scaled_im, dtype=np.float32
                ),
                cell_size
            )

            hog_height, hog_width, hog_channels = hog_features.shape

            if hog_height < template_size or hog_width < template_size:
                break

            # Sliding windows over HOG cells
            windows = sliding_window_view(
                hog_features,
                (template_size, template_size),
                axis=(0, 1)
            )

            # windows shape:
            # (rows, cols, channels, template_h, template_w)
            # Move channels to the final dimension
            windows = np.moveaxis(windows, 2, -1)

            # Compute SVM scores for all windows
            score_map = np.einsum(
                'ijhwc,hwc->ij',
                windows,
                svm_template,
                optimize=True
            )

            score_map += bias

            # Select candidate detections
            y_positions, x_positions = np.where(
                score_map > confidence_threshold
            )

            if len(x_positions) > 0:

                scores = score_map[
                    y_positions, x_positions
                ].astype(np.float32)

                # Convert scaled-image coordinates
                # back to original-image coordinates
                x_min = x_positions * cell_size / scale
                y_min = y_positions * cell_size / scale

                x_max = (
                    x_positions * cell_size + win_size
                ) / scale

                y_max = (
                    y_positions * cell_size + win_size
                ) / scale

                boxes = np.column_stack((
                    x_min, y_min, x_max, y_max
                )).astype(np.float32)

                all_bboxes.append(boxes)
                all_confidences.append(scores)

            if verbose:
                print(
                    "Scale:", round(scale, 3),
                    "Candidates:", len(x_positions)
                )

            # Move to the next pyramid level
            scale *= scale_factor

        # Combine detections from all scales
        if len(all_bboxes) > 0:
            cur_bboxes = np.vstack(all_bboxes)
            cur_confidences = np.hstack(all_confidences)
        else:
            cur_bboxes = np.empty((0, 4), dtype=np.float32)
            cur_confidences = np.empty(0, dtype=np.float32)

        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################

        ### non-maximum suppression ###
        # non_max_supr_bbox() can actually get somewhat slow with thousands of
        # initial detections. You could pre-filter the detections by confidence,
        # e.g. a detection with confidence -1.1 will probably never be
        # meaningful. You probably _don't_ want to threshold at 0.0, though. You
        # can get higher recall with a lower threshold. You should not modify
        # anything in non_max_supr_bbox(). If you want to try your own NMS methods,
        # please create another function.

        idsort = np.argsort(-cur_confidences)[:topk]
        cur_bboxes = cur_bboxes[idsort]
        cur_confidences = cur_confidences[idsort]

        is_valid_bbox = non_max_suppression_bbox(cur_bboxes, cur_confidences,
            im_shape, verbose=verbose)
        
        is_valid_bbox = np.asarray(is_valid_bbox, dtype=bool)

        print('NMS done, {:d} detections passed'.format(sum(is_valid_bbox)))
        cur_bboxes = cur_bboxes[is_valid_bbox]
        cur_confidences = cur_confidences[is_valid_bbox]

        bboxes = np.vstack((bboxes, cur_bboxes))
        confidences = np.hstack((confidences, cur_confidences))
        image_ids.extend([im_id] * len(cur_confidences))

    return bboxes, confidences, image_ids
