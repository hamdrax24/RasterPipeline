#include <SDL.h>
#include <chrono>
#include "stdafx.h"
#include "rasterizer.h"
#include "modelloader.h"

using namespace DirectX;


XMVECTOR g_cameraposition = XMVectorSet(5.0f, 5.0f, -5.0f, 1.0f);
XMVECTOR g_camerato = XMVectorSet(0.0f, 0.0f, 0.0f, 0.0f);
XMVECTOR g_cameradirection = XMVector3Normalize(g_camerato - g_cameraposition);
XMVECTOR g_cameraup = XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);

XMMATRIX g_scalematrix = XMMatrixScaling(1.f, 1.f, -1.f);
XMMATRIX g_projmatrix = XMMatrixPerspectiveFovLH(45.0f, float(m_width) / float(m_height), 1.0f, 15000.0f);
XMMATRIX g_viewmatrix = XMMatrixLookToLH(g_cameraposition, g_cameradirection, g_cameraup);
XMMATRIX g_projviewmatrix = XMMatrixMultiply(g_viewmatrix, g_projmatrix);

std::vector<float> g_vertexbuffer;
std::vector<int32_t> g_indexbuffer;

int main(int argc, char* args[])
{
	SDL_Window* sdlwindow = NULL;
	SDL_Surface* screensurface = NULL;
	SDL_Renderer* sdlrenderer = NULL;

	// Setup multi-threading
	std::thread rasterthread;
	
	SetThreadAffinityMask(GetCurrentThread(), 0x1);
	SetThreadAffinityMask(rasterthread.native_handle(), 0x4);

	LoadModel(g_vertexbuffer, g_indexbuffer);
	
	g_indexbuffer.resize((g_indexbuffer.size() + 31) & ~31, 0);
	g_vertexbuffer.resize((g_vertexbuffer.size() + 31) & ~31, 0);

	float* vertexbuffer = g_vertexbuffer.data();
	int32_t* indexbuffer = g_indexbuffer.data();

	uint32_t m_trianglecount = g_indexbuffer.size() / 3;

	m_tileoutput = (rastertile*)malloc(524288 * sizeof(rastertile));
	m_depthbuffer = (uint16_t*)malloc(m_blockswidth * m_blocksheight * sizeof(uint16_t) * 64);
	m_triangleoutput = (rasterzplane*)malloc(524288 * sizeof(rasterzplane));
	m_activetiles = (int*)malloc(m_blockswidth * m_blocksheight * sizeof(int));
	m_tilecoverage = (uint64_t*)malloc(m_blockswidth * m_blocksheight * sizeof(uint64_t));

	// Preprocess values11
	preprocess_indexbuffer(indexbuffer, m_trianglecount * 3);
	precompute_coverage_table(m_coveragetable);


	if (SDL_Init(SDL_INIT_VIDEO) < 0)
	{
		printf("SDL could not initialize! SDL_Error: %s\n", SDL_GetError());
	}
	else
	{
		// Create window
		sdlwindow = SDL_CreateWindow("Triangle binning", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, m_width, m_height, SDL_WINDOW_SHOWN);

		// Create renderer
		sdlrenderer = SDL_CreateRenderer(sdlwindow, -1, SDL_RENDERER_ACCELERATED);

		XMMATRIX projviewmatrix = g_projviewmatrix;
		float* mvp = reinterpret_cast<float*>(&projviewmatrix);

		rescale_matrix(mvp);

		if (sdlwindow == NULL)
		{
			printf("Window could not be created! SDL_Error: %s\n", SDL_GetError());
		}
		else
		{
			// Get window surface
			screensurface = SDL_GetWindowSurface(sdlwindow);

			// Start threads
			rasterthread = std::thread(raster_main, indexbuffer, vertexbuffer, m_trianglecount, mvp, (int*)screensurface->pixels, screensurface->pitch);

			float angle = 0;
			float angledt = M_PI / 1024.0f;
			
			int count = 0;
			double timetaken = 0;

			// Start transformation early in order to hide some latency
			m_rasterstate = 1;

			//Hack to get window to stay up
			SDL_Event e; bool quit = false;
			while (quit == false)
			{
				SDL_PollEvent(&e);
				if (e.type == SDL_QUIT) quit = true;

				XMMATRIX worldwatrix = XMMatrixMultiply(XMMatrixRotationZ(angle), g_scalematrix);
				projviewmatrix = XMMatrixMultiply(worldwatrix, g_projviewmatrix);

				rescale_matrix(mvp);

				// Clear surface
				SDL_FillRect(screensurface, nullptr, 0xff000000);
				clear();


				

				auto raster_start = std::chrono::high_resolution_clock::now();

				merge_main();

				// Start transformation early in order to hide some latency
				m_rasterstate = 1;

				auto raster_duration = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - raster_start);
				
				count++;
				timetaken += raster_duration.count();

				if (count == 1000)
				{
					std::cout << "Raster time: " << (timetaken / 1000.0) << " microseconds \n";
					timetaken = 0;
					count = 0;
				}
				

				blit_to_screen((int*)screensurface->pixels, screensurface->pitch);
				SDL_UpdateWindowSurface(sdlwindow);
				angle += angledt;
			}
		}
	}

	m_rasterstate = 0;

	rasterthread.join();

	free(m_tileoutput);
	free(m_triangleoutput);
	free(m_depthbuffer);
	free(m_activetiles);
	free(m_tilecoverage);

	SDL_DestroyWindow(sdlwindow);

	//Destroy window    
	SDL_DestroyRenderer(sdlrenderer);
	SDL_Quit();

 	return 0;
}