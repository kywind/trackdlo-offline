if __name__ == '__main__':


    parser = argparse.ArgumentParser()
    parser.add_argument('--data_id', type=int, default=-1)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--bimanual', action='store_true')
    parser.add_argument('--text_prompts', type=str, default='')
    args = parser.parse_args()

    args.name = 'qqtt_processed'
    args.bimanual = False
    args.text_prompts = 'white cotton rope.'
    dirs = {
        'qqtt/recording_1': ['1741207393', '1741207437'],
    }
    match_timestamps(args.name, dirs)

    pp = PostProcessor(args.name, args.bimanual, args.text_prompts, cameras=cameras, eef_T=eef_T)
    pp.run_sam2()
    pp.get_tracking()
    pp.get_pcd()
    # pp.clean_pcd()
    # pp.vis_pcd()
    # pp.vis_traj()
    pp.get_sub_episodes()