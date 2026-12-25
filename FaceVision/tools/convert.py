"""Однократная конвертация Intel age-gender-recognition-retail-0013 FP32 в ONNX."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import onnx
from onnx import helper as h, numpy_helper

root = Path(__file__).resolve().parent
net = ET.parse(root / 'net.xml')
weights = (root / 'net.bin').read_bytes()
nodes, params = [], []
def label(i):
    return {'0':'input', '42':'age', '58':'gender'}.get(i, 'n'+i)
def shape(s):
    return list(map(int,s.split(',')))
for layer in net.findall('layers/layer'):
    i = layer.get('id')
    kind = layer.get('type')
    data = layer.find('data')
    if kind in ('Parameter','Result'):
        continue
    if kind == 'Const':
        array = np.frombuffer(weights, '<f4', int(data.get('size'))//4, int(data.get('offset')))
        params.append(numpy_helper.from_array(array.reshape(shape(data.get('shape'))), label(i)))
        continue
    inputs = [label(e.get('from-layer')) for e in net.findall('edges/edge') if e.get('to-layer')==i]
    attrs = {}
    if kind == 'Convolution':
        kind = 'Conv'
        attrs.update(kernel_shape=list(params[-1].dims)[2:], pads=shape(data.get('pads_begin'))*2)
    if kind == 'MaxPool':
        attrs.update(kernel_shape=[3,3], strides=[2,2], ceil_mode=1)
    if kind == 'SoftMax':
        attrs.update(axis=1)
    kind = {'ReLU':'Relu','SoftMax':'Softmax'}.get(kind,kind)
    nodes.append(h.make_node(kind, inputs, [label(i)], **attrs))
def tensor(name,dims):
    return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, dims)
graph = h.make_graph(nodes,'Intel age-gender-recognition-retail-0013',
    [tensor('input',[1,3,62,62])],[tensor('age',[1,1,1,1]),tensor('gender',[1,2,1,1])],params)
model = h.make_model(graph, opset_imports=[h.make_opsetid('',13)], ir_version=8)
onnx.checker.check_model(model,full_check=True)
onnx.save(model,root.parent/'assets/age_gender.onnx')
