#!/usr/bin/env python3
"""Benchmark CUDA ``kaolin.ops.mesh.check_sign`` on an NVIDIA A100.

Run after building Kaolin with CUDA support:

    python tests/benchmarks/mesh/benchmark_check_sign.py --warmup 20 --iterations 100
"""

import argparse
import time

import torch

from kaolin.ops.mesh import check_sign


def make_mesh(num_faces, device):
    verts = torch.tensor(
        [[-1., -1., -1.], [-1., -1., 1.], [-1., 1., -1.], [-1., 1., 1.],
         [1., -1., -1.], [1., -1., 1.], [1., 1., -1.], [1., 1., 1.]],
        device=device)
    faces = torch.tensor(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
         [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
         [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
        device=device, dtype=torch.long)
    if num_faces > len(faces):
        faces = torch.cat((faces, torch.zeros(
            (num_faces - len(faces), 3), device=device, dtype=torch.long)))
    return verts.unsqueeze(0), faces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iterations', type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')

    device = torch.device('cuda')
    for num_points, num_faces in ((1024, 1024), (16384, 1024),
                                  (1024, 16384), (16384, 16384)):
        points = torch.rand((1, num_points, 3), device=device) * 3 - 1.5
        verts, faces = make_mesh(num_faces, device)
        for _ in range(args.warmup):
            check_sign(verts, faces, points)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(args.iterations):
            check_sign(verts, faces, points)
        torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) / args.iterations
        throughput = num_points * num_faces / elapsed / 1e9
        print(
            f'points={num_points:>7} faces={num_faces:>7} '
            f'time={elapsed * 1e3:8.3f} ms throughput={throughput:8.3f} Gtests/s')


if __name__ == '__main__':
    main()
