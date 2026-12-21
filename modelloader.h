#pragma once
#define TINYOBJLOADER_IMPLEMENTATION
#include "tinyobjloader.h"
#include <unordered_map>
#include <vector>

const std::string MODEL_PATH = "models\\stanford-bunny.obj";

struct Vertex
{
	float x, y, z, w;

	bool operator==(const Vertex& other) const
	{
		return x == other.x && y == other.y && z == other.z;
	}
};

namespace std
{
	template<> struct hash<Vertex> {
		size_t operator()(Vertex const& vertex) const {
			return long(vertex.x) ^ long(vertex.y) ^ long(vertex.z);
		}
	};
}
void LoadModel(std::vector<float> &vbuff, std::vector<int32_t>& ibuff)
{
	tinyobj::attrib_t attrib;
	std::vector<tinyobj::shape_t> shapes;
	std::vector<tinyobj::material_t> materials;
	std::string err;

	if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &err, MODEL_PATH.c_str()))
	{
		throw std::runtime_error(err);
	}

	std::unordered_map<Vertex, uint32_t> uniquevertex;

	for (const auto& shape : shapes)
	{
		for (const auto& index : shape.mesh.indices)
		{
			Vertex vertex{};

			vertex.x = attrib.vertices[3 * index.vertex_index + 0];
			vertex.y = attrib.vertices[3 * index.vertex_index + 1];
			vertex.z = attrib.vertices[3 * index.vertex_index + 2];
			vertex.w = 1.0f;

			if (uniquevertex.count(vertex) == 0)
			{
				uniquevertex[vertex] = static_cast<int32_t>(vbuff.size() / 4);

				vbuff.push_back(vertex.x);
				vbuff.push_back(vertex.z);
				vbuff.push_back(-vertex.y);
				vbuff.push_back(1.0f);
			}

			ibuff.push_back(uniquevertex[vertex]);
		}
	}
}