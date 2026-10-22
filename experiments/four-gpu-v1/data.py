"""Assemble the fixed seen-development and sealed sets using metadata only."""
import json
import os
from pathlib import Path

WORK = Path(__file__).resolve().parent
INPUT_NAMES = ('safe_pool_rows.json', 'safe_pool_images.json', 'old_selection.json', 'vote_selection.json', 'cluster_audit.json')
ROW_FIELDS = ('id', 'source_index', 'source_filename', 'img_filename', 'width', 'height', 'encoded_sha256', 'rgb_sha256', 'cluster_id', 'instruction', 'platform', 'ui_type')
FORBIDDEN = {'bbox', 'bbox_xyxy', 'target_bbox', 'in_bbox', 'any_correct', 'group_correct', 'baseline_hit', 'variant_hit', 'full_hit'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assert_no_labels(value):
    if isinstance(value, dict):
        require(not FORBIDDEN.intersection(value), 'Label/correctness field in metadata input')
        for child in value.values(): assert_no_labels(child)
    elif isinstance(value, list):
        for child in value: assert_no_labels(child)


def build_selection(safe_pool_rows, safe_pool_images, old_selection, vote_selection, cluster_audit):
    """Return exactly 192 dev and 253 sealed canonical, cluster-disjoint rows.

    Dev ordering is the previous 64 dev rows, then the previous 128 screen rows.
    The sealed set retains its original ordering and membership.
    """
    for value in (safe_pool_rows, safe_pool_images, old_selection, vote_selection, cluster_audit):
        assert_no_labels(value)
    require(isinstance(safe_pool_rows, list) and isinstance(safe_pool_images, list), 'Pool inputs must be lists')
    row_by_id = {row['id']: row for row in safe_pool_rows}
    image_by_name = {image['filename']: image for image in safe_pool_images}
    require(len(row_by_id) == len(safe_pool_rows), 'Duplicate safe-pool IDs')
    require(len(image_by_name) == len(safe_pool_images), 'Duplicate image filenames')
    cluster_by_rgb = {}
    for cluster in cluster_audit['clusters']:
        for rgb in cluster['unique_rgb_sha256']:
            require(rgb not in cluster_by_rgb, 'RGB hash appears in multiple clusters')
            cluster_by_rgb[rgb] = cluster['cluster_id']

    def canonical(source):
        identity = source['id']
        require(identity in row_by_id, 'Selected ID missing from safe pool')
        row = row_by_id[identity]
        index = row['source_index']
        require(isinstance(index, int) and not isinstance(index, bool) and identity == 'v2-' + str(index), 'Safe-pool ID/index mismatch')
        image = image_by_name[row['img_filename']]
        require(row['eligible'] is True and image['eligible'] is True, 'Selected row/image is excluded by the prepared pool')
        require(row['image_group'] == image['rgb_sha256'], 'Safe-pool RGB identity mismatch')
        require(image['rgb_sha256'] in cluster_by_rgb, 'Selected image lacks a recorded cluster')
        result = dict(id=identity, source_index=index, source_filename=row['img_filename'], img_filename=image['local_path'], width=image['width'], height=image['height'], encoded_sha256=image['encoded_sha256'], rgb_sha256=image['rgb_sha256'], cluster_id=cluster_by_rgb[image['rgb_sha256']], instruction=row['instruction'], platform=row['platform'], ui_type=row['data_type'])
        # Every supplied overlapping identity field must match; old context rows
        # use image_group where later rows use rgb_sha256.
        for key in ROW_FIELDS:
            if key in source: require(source[key] == result[key], 'Previous selection identity differs: ' + key)
        if 'image_group' in source:
            require(source['image_group'] == result['rgb_sha256'], 'Previous selection RGB identity differs')
        require(isinstance(result['width'], int) and result['width'] > 0 and isinstance(result['height'], int) and result['height'] > 0, 'Invalid recorded image dimensions')
        return result

    old_dev = old_selection['dev']; vote_screen = vote_selection['screen']; vote_sealed = vote_selection['sealed']
    require((len(old_dev), len(vote_screen), len(vote_sealed)) == (64, 128, 253), 'Expected previous 64 dev / 128 screen / 253 sealed rows')
    selection = {'dev': [canonical(row) for row in old_dev + vote_screen], 'sealed': [canonical(row) for row in vote_sealed]}
    combined = selection['dev'] + selection['sealed']
    require(len({row['id'] for row in combined}) == 445, 'Duplicate IDs across dev and sealed')
    require(len({row['cluster_id'] for row in combined}) == 445, 'Duplicate/overlapping image clusters across dev and sealed')
    require(len({row['rgb_sha256'] for row in combined}) == 445, 'Duplicate RGB images across dev and sealed')
    return selection


def prepare(work=WORK):
    """Read five whitelisted metadata files and exclusively save selection.json."""
    work = Path(work)
    values = [json.loads((work / name).read_bytes()) for name in INPUT_NAMES]
    selection = build_selection(*values)
    with (work / 'selection.json').open('x') as stream:
        json.dump(selection, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return selection


if __name__ == '__main__':
    result = prepare()
    print(json.dumps({'dev': len(result['dev']), 'sealed': len(result['sealed']), 'labels_accessed': False}))
