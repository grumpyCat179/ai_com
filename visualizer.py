# visualizer.py
# Final version: A robust, resizable window with two distinct, non-overlapping
# panels for the simulation grid and the information display.

import pygame
import torch
from collections import deque
import config
from vocabulary import VOCABULARY

class Visualizer:
    def __init__(self, grid_size):
        pygame.init()
        self.grid_size = grid_size
        
        # --- FINAL FIX: Layout calculation for separate panels ---
        # The window is divided into a square grid panel and a side info panel.
        self.grid_panel_size = config.WINDOW_HEIGHT
        self.info_panel_width = 400
        self.window_width = self.grid_panel_size + self.info_panel_width
        self.window_height = self.grid_panel_size
        
        self.screen = pygame.display.set_mode((self.window_width, self.window_height), pygame.RESIZABLE)
        pygame.display.set_caption("Codex Vecta - Inspector")
        
        self.font_sm = pygame.font.Font(None, 24)
        self.font_md = pygame.font.Font(None, 28)
        self.font_lg = pygame.font.Font(None, 36)

        self.paused = False
        self.step_mode = False
        
        self.reward_history = deque(maxlen=100) 

    def handle_events(self):
        """Handle user input for interactive controls and resizing."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.VIDEORESIZE:
                # --- FINAL FIX: Robust resizing logic for the two-panel layout ---
                self.window_height = event.h
                self.window_width = event.w
                self.grid_panel_size = self.window_height # Grid is always a square matching the window height
                self.info_panel_width = self.window_width - self.grid_panel_size
                
                # Enforce a minimum width for the info panel
                if self.info_panel_width < 350:
                    self.info_panel_width = 350
                    self.grid_panel_size = self.window_width - self.info_panel_width
                
                if self.grid_panel_size < 1: self.grid_panel_size = 1
                self.window_height = self.grid_panel_size # Keep window height matching grid size
                
                self.screen = pygame.display.set_mode((self.window_width, self.window_height), pygame.RESIZABLE)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_p:
                    self.paused = not self.paused
                if event.key == pygame.K_s and self.paused:
                    self.step_mode = True
        return True

    def draw(self, state, update_step, tick, total_reward, total_optimizations, message_tokens, vector_policy, values):
        """Main drawing function."""
        if not self.handle_events():
            return 'quit'

        self.screen.fill(config.INFO_PANEL_BG) # Fill with a neutral background
        
        self.draw_grid_panel(state) 
        self.draw_info_panel(update_step, tick, total_reward, total_optimizations, message_tokens, values)
        
        pygame.display.flip()
        
        if self.step_mode:
            self.step_mode = False
            return 'running'
        
        return 'paused' if self.paused else 'running'

    def draw_grid_panel(self, state_tensor):
        # Create a dedicated surface for the grid
        grid_surface = self.screen.subsurface(pygame.Rect(0, 0, self.grid_panel_size, self.grid_panel_size))
        grid_surface.fill(config.BACKGROUND_COLOR)
        cell_size = self.grid_panel_size // self.grid_size

        walls = (state_tensor[0] == 1).nonzero(as_tuple=False).tolist()
        agent_pos_list = (state_tensor[1] == 1).nonzero(as_tuple=False).tolist()
        target_pos_list = (state_tensor[2] == 1).nonzero(as_tuple=False).tolist()

        for y, x in walls:
            rect = pygame.Rect(x * cell_size, y * cell_size, cell_size, cell_size)
            pygame.draw.rect(grid_surface, config.WALL_COLOR, rect)
            
        if target_pos_list:
            target_y, target_x = target_pos_list[0]
            rect = pygame.Rect(target_x * cell_size, target_y * cell_size, cell_size, cell_size)
            pygame.draw.rect(grid_surface, config.MARKED_CELL_COLOR, rect)
            
        if agent_pos_list:
            agent_y, agent_x = agent_pos_list[0]
            rect = pygame.Rect(agent_x * cell_size, agent_y * cell_size, cell_size, cell_size)
            pygame.draw.rect(grid_surface, config.AGENT_B_COLOR, rect)

    def draw_info_panel(self, update_step, tick, total_reward, total_optimizations, message_tokens, values):
        panel_x = self.grid_panel_size
        
        y_offset = 20

        def render(text, font, color, y, center_x=False):
            surface = font.render(text, True, color)
            x = panel_x + 20
            if center_x:
                x = panel_x + (self.info_panel_width - surface.get_width()) // 2
            self.screen.blit(surface, (x, y))
            return y + surface.get_height() + 5

        y_offset = render("Inspector", self.font_lg, config.TEXT_HEADER_COLOR, y_offset, center_x=True) + 15
        
        render(f"Update Step: {update_step}", self.font_md, config.TEXT_COLOR, y_offset)
        y_offset = render(f"Rollout Tick: {tick}", self.font_md, config.TEXT_COLOR, y_offset + 30) + 15

        render("Controls:", self.font_md, config.TEXT_HEADER_COLOR, y_offset)
        status_text = "PAUSED" if self.paused else "RUNNING"
        status_color = (255, 100, 100) if self.paused else (100, 255, 100)
        render(f"[P] Status: {status_text}", self.font_sm, status_color, y_offset + 30)
        y_offset = render(f"[S] Step (if paused)", self.font_sm, config.TEXT_COLOR, y_offset + 55) + 25

        y_offset = render("Oracle's Message:", self.font_md, config.TEXT_HEADER_COLOR, y_offset) + 5
        message_words = ' '.join([VOCABULARY[t] for t in message_tokens if t < len(VOCABULARY)])
        render(message_words, self.font_sm, config.TEXT_HIGHLIGHT_COLOR, y_offset, center_x=True)
        y_offset += 40

        y_offset = render("Agent Value Estimates:", self.font_md, config.TEXT_HEADER_COLOR, y_offset)
        render(f"Oracle (A): {values[0]:.4f}", self.font_sm, config.TEXT_COLOR, y_offset + 30)
        y_offset = render(f"Vector (B): {values[1]:.4f}", self.font_sm, config.TEXT_COLOR, y_offset + 55) + 25
        
        self.reward_history.append(total_reward)
        self.draw_reward_graph(y_offset, panel_x)

    def draw_reward_graph(self, y_pos, panel_x):
        graph_x = panel_x + 20
        graph_w = self.info_panel_width - 40
        graph_h = 150
        if y_pos + graph_h > self.window_height: return

        graph_rect = pygame.Rect(graph_x, y_pos, graph_w, graph_h)
        pygame.draw.rect(self.screen, config.GRAPH_BG_COLOR, graph_rect)

        if len(self.reward_history) < 2: return
        
        max_val = max(self.reward_history) if self.reward_history else 0
        min_val = min(self.reward_history) if self.reward_history else 0
        val_range = max_val - min_val if max_val > min_val else 1

        points = []
        for i, reward in enumerate(self.reward_history):
            x = graph_x + (i / (len(self.reward_history) - 1)) * graph_w
            y = y_pos + graph_h - ((reward - min_val) / val_range) * graph_h
            points.append((x, y))
        
        if len(points) > 1:
            pygame.draw.lines(self.screen, config.GRAPH_LINE_COLOR, False, points, 2)
