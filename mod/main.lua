local IsaacRL = RegisterMod("Isaac RL Bridge", 1)
local socket = require("socket")

-- Configuration
local HOST = "127.0.0.1"
-- local PORT = 5555
local FRAME_SKIP = 6  -- Agent makes a decision every 6 game ticks (10 Hz)

-- State variables
local tcp = nil
local connected = false
local waiting_for_restart = false
local restart_retry_ticks = 0
local current_action = { move_x = 0.0, move_y = 0.0, shoot_x = 0.0, shoot_y = 0.0 }
local tick_counter = 0

local function reset_action()
    current_action.move_x = 0.0
    current_action.move_y = 0.0
    current_action.shoot_x = 0.0
    current_action.shoot_y = 0.0
end

-- Control how many instances for learning parallel
local BASE_PORT = 5555
local MAX_INSTANCES = 8

-- 1. Connect to Python Server
local function connect_to_python()
    if tcp then tcp:close() end
    for offset = 0, MAX_INSTANCES - 1 do
        local candidate = socket.tcp()
        candidate:settimeout(0.05)
        local ok = candidate:connect(HOST, BASE_PORT + offset)
        if ok then
            candidate:settimeout(15.0)
            candidate:setoption("tcp-nodelay", true)
            tcp = candidate
            connected = true
            waiting_for_restart = false
            restart_retry_ticks = 0
            reset_action()
            Isaac.ConsoleOutput("[IsaacRL] Connected on port " .. (BASE_PORT + offset) .. "\n")
            return
        else
            candidate:close()
        end
    end
    connected = false
end

-- Format:
-- tick|hp|max_hp|px|py|vx|vy|tl_x|tl_y|br_x|br_y|is_clear|room_type|room_idx|item_count|obstacles|enemies|projectiles|doors|pickups
local function serialize_state()
    local game = Game()
    local level = game:GetLevel()
    local room = game:GetRoom()
    local player = Isaac.GetPlayer(0)

    local pos = player.Position
    local vel = player.Velocity
    local hp = player:GetHearts() + player:GetSoulHearts()
    local max_hp = player:GetMaxHearts()
    local is_clear = room:IsClear() and 1 or 0
    local room_type = room:GetType()
    local room_idx = level:GetCurrentRoomIndex()
    local item_count = player:GetCollectibleCount()

    local tl = room:GetTopLeftPos()
    local br = room:GetBottomRightPos()

    -- 1. 8-directional short-range collision feelers (36 units around player)
    local dirs = {
        {0, -36}, {0, 36}, {-36, 0}, {36, 0},
        {-26, -26}, {26, -26}, {-26, 26}, {26, 26}
    }
    local obs_rays = {}
    for _, d in ipairs(dirs) do
        local check_pos = Vector(pos.X + d[1], pos.Y + d[2])
        local col = room:GetGridCollisionAtPos(check_pos)
        -- GridCollisionClass.COLLISION_NONE == 0
        table.insert(obs_rays, col == 0 and "0" or "1")
    end

    -- 2. Doors (Slots 0 to 7) with TargetRoomIndex
    local doors = {}
    for slot = 0, 7 do
        local door = room:GetDoor(slot)
        if door ~= nil then
            local is_open = door:IsOpen() and 1 or 0
            local target_type = door.TargetRoomType
            local target_idx = door.TargetRoomIndex
            table.insert(doors, string.format(
                "%.1f,%.1f,%d,%d,%d",
                door.Position.X, door.Position.Y, is_open, target_type, target_idx
            ))
        end
    end

    -- 3. Enemies, Projectiles, and Free Pickups/Items
    local enemies = {}
    local projectiles = {}
    local pickups = {}

    for _, entity in ipairs(Isaac.GetRoomEntities()) do
        if entity:IsActiveEnemy(false) and entity:IsVulnerableEnemy() then
            table.insert(enemies, string.format(
                "%.1f,%.1f,%.2f,%.2f,%.1f",
                entity.Position.X, entity.Position.Y, entity.Velocity.X, entity.Velocity.Y, entity.HitPoints
            ))
        elseif entity.Type == EntityType.ENTITY_PROJECTILE then
            table.insert(projectiles, string.format(
                "%.1f,%.1f,%.2f,%.2f",
                entity.Position.X, entity.Position.Y, entity.Velocity.X, entity.Velocity.Y
            ))
        elseif entity.Type == EntityType.ENTITY_PICKUP then
            local pickup = entity:ToPickup()
            if pickup ~= nil and not pickup:IsShopItem() and (entity.Variant ~= PickupVariant.PICKUP_COLLECTIBLE or entity.SubType > 0) then
                table.insert(pickups, string.format(
                    "%.1f,%.1f,%d,%d",
                    entity.Position.X, entity.Position.Y, entity.Variant, entity.SubType
                ))
            end
        end
    end

    return string.format(
        "%d|%d|%d|%.1f|%.1f|%.2f|%.2f|%.1f|%.1f|%.1f|%.1f|%d|%d|%d|%d|%s|%s|%s|%s|%s\n",
        tick_counter, hp, max_hp, pos.X, pos.Y, vel.X, vel.Y,
        tl.X, tl.Y, br.X, br.Y, is_clear, room_type, room_idx, item_count,
        table.concat(obs_rays, ","),
        table.concat(enemies, ";"),
        table.concat(projectiles, ";"),
        table.concat(doors, ";"),
        table.concat(pickups, ";")
    )
end

-- 3. Parse Python's Action Response
local function parse_action(msg)
    local mx, my, sx, sy = string.match(msg, "([^,]+),([^,]+),([^,]+),([^,]+)")
    if mx then
        current_action.move_x = tonumber(mx)
        current_action.move_y = tonumber(my)
        current_action.shoot_x = tonumber(sx)
        current_action.shoot_y = tonumber(sy)
    end
end

-- 4. Post-Game-Started Hook (Unblocks IPC once the new run is fully loaded)
function IsaacRL:on_game_started(is_continued)
    waiting_for_restart = false
    restart_retry_ticks = 0
    tick_counter = 0
    reset_action()
end

-- 5. Main Simulation Tick
function IsaacRL:on_update()
    tick_counter = tick_counter + 1

    -- Retry restart every 15 ticks if engine ignored it during a room transition
    if waiting_for_restart then
        restart_retry_ticks = restart_retry_ticks + 1
        if restart_retry_ticks >= 15 then
            restart_retry_ticks = 0
            Isaac.ExecuteCommand("restart")
        end
        return
    end

    if not connected then
        if tick_counter % 60 == 0 then connect_to_python() end
        return
    end

    if tick_counter % FRAME_SKIP ~= 0 then
        return
    end

    local ok, payload = pcall(serialize_state)
    if not ok then
        Isaac.ConsoleOutput("[IsaacRL] Serialize error: " .. tostring(payload) .. "\n")
        return
    end
    local bytes, err = tcp:send(payload)
    if not bytes then
        connected = false
        reset_action()
        Isaac.ConsoleOutput("[IsaacRL] Lost connection: " .. tostring(err) .. "\n")
        return
    end

    local reply, recv_err = tcp:receive("*l")
    if not reply then
        connected = false
        reset_action()
        return
    end

    if string.sub(reply, 1, 5) == "RESET" then
        waiting_for_restart = true
        restart_retry_ticks = 0
        reset_action()
        Isaac.ExecuteCommand("restart")
    else
        parse_action(reply)
    end
end

-- 6. Input Injection Hook
function IsaacRL:on_input(entity, hook, action)
    if not connected then
        return nil
    end

    -- Prevent co-op Player 2 from ever spawning during training
    if ButtonAction.ACTION_JOINMULTIPLAYER and action == ButtonAction.ACTION_JOINMULTIPLAYER then
        if hook == InputHook.IS_ACTION_PRESSED or hook == InputHook.IS_ACTION_TRIGGERED then
            return false
        elseif hook == InputHook.GET_ACTION_VALUE then
            return 0.0
        end
    end

    if entity == nil or entity.Type ~= EntityType.ENTITY_PLAYER then
        return nil
    end

    local val = nil
    if action == ButtonAction.ACTION_LEFT then
        val = current_action.move_x < 0 and math.abs(current_action.move_x) or 0.0
    elseif action == ButtonAction.ACTION_RIGHT then
        val = current_action.move_x > 0 and current_action.move_x or 0.0
    elseif action == ButtonAction.ACTION_UP then
        val = current_action.move_y < 0 and math.abs(current_action.move_y) or 0.0
    elseif action == ButtonAction.ACTION_DOWN then
        val = current_action.move_y > 0 and current_action.move_y or 0.0
    elseif action == ButtonAction.ACTION_SHOOTLEFT then
        val = current_action.shoot_x < 0 and math.abs(current_action.shoot_x) or 0.0
    elseif action == ButtonAction.ACTION_SHOOTRIGHT then
        val = current_action.shoot_x > 0 and current_action.shoot_x or 0.0
    elseif action == ButtonAction.ACTION_SHOOTUP then
        val = current_action.shoot_y < 0 and math.abs(current_action.shoot_y) or 0.0
    elseif action == ButtonAction.ACTION_SHOOTDOWN then
        val = current_action.shoot_y > 0 and current_action.shoot_y or 0.0
    end

    if val == nil then
        return nil
    end

    if hook == InputHook.IS_ACTION_PRESSED or hook == InputHook.IS_ACTION_TRIGGERED then
        return val > 0.5
    elseif hook == InputHook.GET_ACTION_VALUE then
        return val
    end
end

IsaacRL:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, IsaacRL.on_game_started)
IsaacRL:AddCallback(ModCallbacks.MC_POST_UPDATE, IsaacRL.on_update)
IsaacRL:AddCallback(ModCallbacks.MC_INPUT_ACTION, IsaacRL.on_input)