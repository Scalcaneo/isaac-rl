local IsaacRL = RegisterMod("Isaac RL Bridge", 1)
local socket = require("socket")

-- Configuration
local HOST = os.getenv("ISAAC_RL_HOST") or "127.0.0.1"
local BASE_PORT = tonumber(os.getenv("ISAAC_RL_BASE_PORT")) or 5555
local MAX_INSTANCES = tonumber(os.getenv("ISAAC_RL_MAX_ENVS")) or 16
local BOSS_START_PORT = tonumber(os.getenv("ISAAC_RL_BOSS_START_PORT")) or 5567
local FRAME_SKIP = 6  -- Agent makes a decision every 6 game ticks (10 Hz)

-- State variables
local tcp = nil
local connected = false
local is_boss_curriculum = false
local waiting_for_restart = false
local restart_retry_ticks = 0
local restart_cooldown_ticks = 0
local pending_boss_stage_advance = false
local pending_boss_warp = false
local boss_stage_level = 1
local current_action = { move_x = 0.0, move_y = 0.0, shoot_x = 0.0, shoot_y = 0.0 }
local tick_counter = 0

-- 8-direction grid collision sensors (1 tile = 40 units, 2 tiles = 80 units)
local DIRS_8 = {
    Vector(1, 0), Vector(0.707, 0.707), Vector(0, 1), Vector(-0.707, 0.707),
    Vector(-1, 0), Vector(-0.707, -0.707), Vector(0, -1), Vector(0.707, -0.707)
}

local function reset_action()
    current_action.move_x = 0.0
    current_action.move_y = 0.0
    current_action.shoot_x = 0.0
    current_action.shoot_y = 0.0
end

local function close_tcp()
    if tcp then
        pcall(function() tcp:close() end)
        tcp = nil
    end
    connected = false
    is_boss_curriculum = false
    waiting_for_restart = false
    restart_retry_ticks = 0
    restart_cooldown_ticks = 0
    pending_boss_stage_advance = false
    pending_boss_warp = false
    reset_action()
end

local function read_port_file_fallback()
    local mod_path = IsaacRL.Name
    local f = io.open("mods/" .. mod_path .. "/port.txt", "r")
    if f then
        local txt = f:read("*all")
        f:close()
        local p = tonumber(txt and txt:match("%d+"))
        if p then return p end
    end
    return nil
end

local function connect_to_python()
    close_tcp()

    local explicit_port = tonumber(os.getenv("ISAAC_RL_PORT")) or read_port_file_fallback()
    local explicit_boss = os.getenv("ISAAC_RL_BOSS")

    if explicit_port then
        local candidate = socket.tcp()
        candidate:settimeout(0.05)
        local ok = candidate:connect(HOST, explicit_port)
        if ok then
            candidate:settimeout(15.0)
            candidate:setoption("tcp-nodelay", true)
            tcp = candidate
            connected = true
            if explicit_boss == "1" or string.lower(tostring(explicit_boss)) == "true" then
                is_boss_curriculum = true
            elseif explicit_boss == "0" or string.lower(tostring(explicit_boss)) == "false" then
                is_boss_curriculum = false
            else
                is_boss_curriculum = (explicit_port >= BOSS_START_PORT)
            end
            waiting_for_restart = false
            restart_retry_ticks = 0
            restart_cooldown_ticks = 0
            Isaac.ConsoleOutput(string.format("[IsaacRL] Connected on port %d (boss=%s)\n", explicit_port, tostring(is_boss_curriculum)))
            return
        else
            candidate:close()
        end
    end

    for offset = 0, MAX_INSTANCES - 1 do
        local port = BASE_PORT + offset
        local candidate = socket.tcp()
        candidate:settimeout(0.05)
        local ok = candidate:connect(HOST, port)
        if ok then
            candidate:settimeout(15.0)
            candidate:setoption("tcp-nodelay", true)
            tcp = candidate
            connected = true
            is_boss_curriculum = (port >= BOSS_START_PORT)
            waiting_for_restart = false
            restart_retry_ticks = 0
            restart_cooldown_ticks = 0
            Isaac.ConsoleOutput(string.format("[IsaacRL] Connected on port %d (boss=%s)\n", port, tostring(is_boss_curriculum)))
            return
        else
            candidate:close()
        end
    end
end

local function clear_projectiles()
    for _, entity in ipairs(Isaac.GetRoomEntities()) do
        if entity.Type == EntityType.ENTITY_PROJECTILE then
            entity:Remove()
        end
    end
end

local function warp_to_boss_room()
    local game = Game()
    local level = game:GetLevel()
    local rooms = level:GetRooms()
    local boss_grid_idx = nil

    for i = 0, rooms.Size - 1 do
        local desc = rooms:Get(i)
        if desc and desc.Data and desc.Data.Type == RoomType.ROOM_BOSS then
            boss_grid_idx = desc.SafeGridIndex
            break
        end
    end

    if boss_grid_idx ~= nil then
        game:StartRoomTransition(boss_grid_idx, Direction.NO_DIRECTION, RoomTransitionAnim.FADE)
    else
        Isaac.ExecuteCommand("goto s.boss.1")
    end
    clear_projectiles()
end

local function prepare_boss_run(advance_stage)
    local player = Isaac.GetPlayer(0)
    if not player then return end

    if player:GetCollectibleCount() == 0 then
        player:AddCollectible(CollectibleType.COLLECTIBLE_SAD_ONION, 0, false)
    end

    if advance_stage then
        boss_stage_level = boss_stage_level + 1
        if boss_stage_level > 6 then
            boss_stage_level = 1
        end
        player:AddHearts(2)
        Isaac.ExecuteCommand("stage " .. tostring(boss_stage_level))
        pending_boss_warp = true
    else
        boss_stage_level = 1
        pending_boss_warp = false
        warp_to_boss_room()
    end
end

local function get_wall_sensors(room, pos)
    local sensors = {}
    for _, dir in ipairs(DIRS_8) do
        for _, dist in ipairs({40.0, 80.0}) do
            local col = room:GetGridCollisionAtPos(pos + dir * dist)
            table.insert(sensors, (col ~= GridCollisionClass.COLLISION_NONE) and "1.0" or "0.0")
        end
    end
    return sensors
end

local function serialize_state()
    local game = Game()
    local level = game:GetLevel()
    local room = game:GetRoom()
    local player = Isaac.GetPlayer(0)
    local pos = player.Position
    local vel = player.Velocity
    local hp = player:GetHearts() + player:GetSoulHearts() + player:GetEternalHearts() + player:GetBoneHearts()
    local max_hp = math.max(player:GetEffectiveMaxHearts() + player:GetSoulHearts() + player:GetBoneHearts(), 1)
    local is_clear = room:IsClear() and 1 or 0
    local room_type = room:GetType()
    local room_idx = level:GetCurrentRoomIndex()
    local stage_num = level:GetStage()
    local item_count = player:GetCollectibleCount()
    local collides_grid = player:CollidesWithGrid() and 1 or 0

    local tl = room:GetTopLeftPos()
    local br = room:GetBottomRightPos()

    local wall_sensors = get_wall_sensors(room, pos)

    local doors = {}
    for slot = 0, DoorSlot.NUM_DOOR_SLOTS - 1 do
        local door = room:GetDoor(slot)
        if door ~= nil then
            local is_open = door:IsOpen() and 1 or 0
            table.insert(doors, string.format(
                "%.1f,%.1f,%d,%d,%d",
                door.Position.X, door.Position.Y, is_open, door.TargetRoomType, door.TargetRoomIndex
            ))
        end
    end

    local enemies = {}
    local projectiles = {}
    local pickups = {}
    local any_los = 0

    for _, entity in ipairs(Isaac.GetRoomEntities()) do
        if entity:IsActiveEnemy(false) and entity:IsVulnerableEnemy() and not entity:IsDead() then
            local has_los = room:CheckLine(pos, entity.Position, 0, 0, false, false) and 1 or 0
            if has_los == 1 then any_los = 1 end
            table.insert(enemies, string.format(
                "%.1f,%.1f,%.2f,%.2f,%.1f,%d",
                entity.Position.X, entity.Position.Y, entity.Velocity.X, entity.Velocity.Y, entity.HitPoints, has_los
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

    local has_poop = 0
    local poop_x, poop_y = 0.0, 0.0
    local best_poop_dist = 999999.0

    local has_trapdoor = 0
    local trap_x, trap_y = 0.0, 0.0

    local grid_size = room:GetGridSize()
    for idx = 0, grid_size - 1 do
        local gent = room:GetGridEntity(idx)
        if gent ~= nil then
            local gtype = gent:GetType()
            if (gtype == GridEntityType.GRID_POOP and gent.State < 1000)
                or (gtype == GridEntityType.GRID_TNT and gent.State < 4) then
                local gpos = room:GetGridPosition(idx)
                local d = pos:Distance(gpos)
                if d < best_poop_dist then
                    best_poop_dist = d
                    poop_x = gpos.X
                    poop_y = gpos.Y
                    has_poop = 1
                end
            elseif gtype == GridEntityType.GRID_TRAPDOOR and is_clear == 1 then
                local gpos = room:GetGridPosition(idx)
                has_trapdoor = 1
                trap_x = gpos.X
                trap_y = gpos.Y
            end
        end
    end

    local extra = string.format(
        "%d,%d,%.1f,%.1f,%d,%d,%.1f,%.1f",
        any_los, has_poop, poop_x, poop_y, stage_num, has_trapdoor, trap_x, trap_y
    )

    return string.format(
        "%d|%.1f|%.1f|%.1f|%.1f|%.2f|%.2f|%.1f|%.1f|%.1f|%.1f|%d|%d|%d|%d|%d|%s|%s|%s|%s|%s|%s\n",
        tick_counter, hp, max_hp, pos.X, pos.Y, vel.X, vel.Y,
        tl.X, tl.Y, br.X, br.Y, is_clear, room_type, room_idx, item_count, collides_grid,
        table.concat(wall_sensors, ","),
        table.concat(enemies, ";"),
        table.concat(projectiles, ";"),
        table.concat(doors, ";"),
        table.concat(pickups, ";"),
        extra
    )
end

local function parse_action(msg)
    local mx, my, sx, sy = string.match(msg, "([^,]+),([^,]+),([^,]+),([^,]+)")
    if mx then
        current_action.move_x = tonumber(mx) or 0.0
        current_action.move_y = tonumber(my) or 0.0
        current_action.shoot_x = tonumber(sx) or 0.0
        current_action.shoot_y = tonumber(sy) or 0.0
    end
end

function IsaacRL:on_game_started(is_continued)
    if is_continued then
        Isaac.ExecuteCommand("restart")
        return
    end
    waiting_for_restart = false
    restart_retry_ticks = 0
    restart_cooldown_ticks = 0
    tick_counter = 0
    reset_action()
    if connected and is_boss_curriculum then
        prepare_boss_run(false)
    end
end

function IsaacRL:on_update()
    if Game():IsPaused() then
        return
    end

    tick_counter = tick_counter + 1

    if restart_cooldown_ticks > 0 then
        restart_cooldown_ticks = restart_cooldown_ticks - 1
        return
    end

    if pending_boss_warp then
        pending_boss_warp = false
        warp_to_boss_room()
        return
    end

    if pending_boss_stage_advance then
        pending_boss_stage_advance = false
        prepare_boss_run(true)
        return
    end

    if waiting_for_restart then
        restart_retry_ticks = restart_retry_ticks + 1
        if restart_retry_ticks >= 24 then
            restart_retry_ticks = 0
            restart_cooldown_ticks = 12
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
    if not ok or not payload then
        Isaac.ConsoleOutput("[IsaacRL] Serialize error: " .. tostring(payload) .. "\n")
        return
    end

    local bytes, err = tcp:send(payload)
    if not bytes then
        close_tcp()
        Isaac.ConsoleOutput("[IsaacRL] Lost connection: " .. tostring(err) .. "\n")
        return
    end

    local reply, recv_err = tcp:receive("*l")
    if not reply then
        close_tcp()
        return
    end

    if string.sub(reply, 1, 5) == "RESET" then
        waiting_for_restart = true
        restart_retry_ticks = 0
        restart_cooldown_ticks = 12
        pending_boss_stage_advance = false
        pending_boss_warp = false
        reset_action()
        Isaac.ExecuteCommand("restart")
    else
        parse_action(reply)
        local room = Game():GetRoom()
        local player = Isaac.GetPlayer(0)
        if is_boss_curriculum and room and room:GetType() == RoomType.ROOM_BOSS and room:IsClear() and player and not player:IsDead() then
            pending_boss_stage_advance = true
        end
    end
end

function IsaacRL:on_input(entity, hook, action)
    if not connected then
        return nil
    end

    if action == ButtonAction.ACTION_MENUCONFIRM then
        local room = Game():GetRoom()
        if room and room:GetType() == RoomType.ROOM_BOSS and not room:IsClear() and room:GetFrameCount() < 12 then
            local pulse = (Game():GetFrameCount() % 2 == 0)
            if hook == InputHook.GET_ACTION_VALUE then
                return pulse and 1.0 or 0.0
            elseif hook == InputHook.IS_ACTION_PRESSED or hook == InputHook.IS_ACTION_TRIGGERED then
                return pulse
            end
        end
        return nil
    end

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