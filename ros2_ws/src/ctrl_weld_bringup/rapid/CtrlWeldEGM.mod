MODULE CtrlWeldEGM
!======================================================================================
! ctrl_weld: EGM joint streaming for ros2_control (abb_hardware_interface).
!
! Load into task T_ROB1 next to the existing program (RobotStudio: right-click
! T_ROB1 > Load Module, or the FlexPendant), then "PP to Routine" ->
! CtrlWeldEGM_run, and run. The procedure is NOT called main, so it does not
! clash with the cell's own program. Requires the RobotWare option
! "Externally Guided Motion" (3124-1) and a UDPUC device (RobotWare 7:
! Configuration > Communication > UDP Unicast Device, cfg SIO/UDPUC_HOST):
!   Name ROB_1, Type UDPUC, RemoteAddress <ROS PC IP>, RemotePortNumber 6511,
!   LocalPortNumber 0
!
! Differences from abb_ros2's TRob1Main.mod (BSD-3, (c) 2018 ABB Schweiz AG):
!   * NO move to a home pose: EGM starts at the current position, so nothing moves
!     until ROS sends a trajectory.
!   * Speed cap: \MaxSpeedDeviation (deg/s) is enforced by the controller on top of
!     whatever ROS sends. 10 deg/s for first tests; raise deliberately later.
!   * On EGM communication loss the robot stops (EGM_STOP_HOLD) and the loop
!     restarts EGM. The ROS driver does not resume a restarted session; restart
!     `make real` (ADR-008).
!======================================================================================

    ! Max joint speed EGM may command [deg/s]. 10 for the first auto-mode tests
    ! (no 250 mm/s manual limit there); raise deliberately later.
    PERS num egm_max_speed_dev := 10;

    LOCAL VAR egmident egm_id;
    ! Convergence condition [deg]: when the robot is within this of the reference.
    LOCAL VAR egm_minmax egm_cond := [-0.1, 0.1];

    PROC CtrlWeldEGM_run()
        EGMReset egm_id;
        EGMGetId egm_id;
        ! "default" = EGM default config; "ROB_1" = Transmission Protocol name.
        EGMSetupUC ROB_1, egm_id, "default", "ROB_1", \Joint;
        EGMActJoint egm_id
                    \J1:=egm_cond \J2:=egm_cond \J3:=egm_cond
                    \J4:=egm_cond \J5:=egm_cond \J6:=egm_cond
                    \MaxSpeedDeviation:=egm_max_speed_dev;
        TPWrite "CtrlWeldEGM: EGM active, waiting for ROS on UDP";
        ! \CondTime must be huge: EGMRunJoint returns once the robot has met the
        ! convergence condition for CondTime seconds (an idle robot meets it), and a
        ! restarted session makes the patched driver stop (ADR-008). Same value as
        ! abb_ros2's TRob1Main.mod.
        WHILE TRUE DO
            EGMRunJoint egm_id, EGM_STOP_HOLD, \J1 \J2 \J3 \J4 \J5 \J6
                        \CondTime:=2000000 \RampOutTime:=5;
        ENDWHILE
    ERROR
        IF ERRNO = ERR_UDPUC_COMM THEN
            TPWrite "CtrlWeldEGM: EGM communication timed out, retrying";
            TRYNEXT;
        ENDIF
    ENDPROC
ENDMODULE
